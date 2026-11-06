"""
generate_dataset.py

Orchestriert den kompletten Ablauf:
  Pools aufbauen (Split-Zuordnung) -> pro Split N Szenen ziehen ->
  Raum aufbauen -> simulieren -> speichern -> Metadaten schreiben.

Passe den KONFIGURATIONS-Block unten an deine tatsaechlichen Pfade an,
dann einfach:  python generate_dataset.py
"""

import argparse
import hashlib
import shutil
import time
from pathlib import Path
from functools import lru_cache

import numpy as np
import librosa
import pyroomacoustics as pra

import json
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import audio_prep
import initialize_room as ir
import metadata
from splitting import (build_speech_pool_from_manifests, build_background_pool,
                       load_sonyc_category_map, load_sonyc_split_map,
                       load_idmt_entries, load_demand_entries, CATEGORY_HEIGHT_RANGES)


# ---------------------------------------------------------------------------
# 1) KONFIGURATION -- hier anpassen
# ---------------------------------------------------------------------------

# Je ein Manifest pro offiziellem, sprecherdisjunktem LibriSpeech-Split
# (gebaut mit build_librispeech_manifest.py). dev-clean = der "val"-Split --
# LibriSpeech nennt Validation nur "dev" statt "val", ist derselbe Zweck.
LIBRISPEECH_MANIFESTS = {
    "train": "./data/speech/librispeech_manifest_train-clean-100.csv", # aus train-clean-100
    "val":   "./data/speech/librispeech_manifest_val-clean.csv", # aus dev-clean
    "test":  "./data/speech/librispeech_manifest_test-clean.csv", # aus test-clean
}
SONYC_FILES = sorted(Path("./data/noise/sonyc").glob("*.wav"))                    
DEMAND_MANIFEST = "./data/noise/demand_segments/demand_segments.csv"   # 10-s-Segmente + Split            
SONYC_ANNOTATIONS_CSV = "./data/noise/sonyc/annotations.csv"       
SONYC_LABELMAP_XLSX = "./data/noise/sonyc/labelmap_sonyc_audioset.xlsx"             
IDMT_MANIFEST = "./data/noise/idmt_traffic/IDMT_Traffic/annotation/idmt_manifest.csv"   # aus der IDMT-Vorbereitung (VAD + Split)
TARGET_SR = 16000
TARGET_LEN_SEC = 10.0
TARGET_LEN = int(TARGET_LEN_SEC * TARGET_SR)

PERMS = [[(i + k) % 4 for i in range(4)] for k in range(4)]

SNR_RANGE_DB = (-5.0, 15.0)
SPEECH_DIST_RANGE = (1.0, 3.0)
DEFAULT_BG_DIST_RANGE = (1.0, 8.0)   # Fallback fuer Kategorie "unknown"
N_BG_SOURCES_RANGE = (1, 4)          # exklusive obere Grenze (rng.integers)

MIC_HEIGHT = 1.2
SOURCE_HEIGHT = 1.6
ROOM_DIM = [50, 50, 4]               # gross genug fuer den groessten geplanten bg-Abstand
FLOOR_MATERIALS = {
                "concrete": pra.Material("rough_concrete"),
                  # Quelle: Ten questions concerning computational urban acoustics, Maarten Hornikx 2016
                "grass": pra.Material(energy_absorption={'coeffs':[0.2, 0.27, 0.38, 0.5, 0.6, 0.63], 'center_freqs': [125, 250, 500, 1000, 2000, 4000]}),
                "asphalt": pra.Material('linoleum_on_concrete') }  # literaturbasiert waehlen/anpassen

# Ziel-RMS je Hintergrundquelle VOR der Simulation (None = Rohpegel behalten).
# Sonst bestimmt die Rohlautstaerke der Datei (Datensatz-abhaengig), welche
# Quelle die Hintergrund-Summe dominiert; der SNR-Faktor in simulate() gilt
# nur fuer die Summe aller Hintergruende.
BG_REF_RMS = 0.05
EVENT_FADE_SEC = 0.03

# Gewichte, mit denen Hintergrundquellen pro Korpus gezogen werden
# (sonst dominiert der Korpus mit den meisten Dateien).
CORPUS_WEIGHTS = {"sonyc": 1.0, "idmt": 0.6, "demand": 0.25}

CONVERSATION_PROB = 0.3          # Anteil Szenen mit 2 Sprechern/Positionen
N_CONVERSATION_POSITIONS = 2     # fest: 2 Sprecher, je 1 Turn (kein Bereich mehr noetig)

# Bewegte Sprecher: ein Sample ist entweder komplett statisch oder alle seine
# Sprecher laufen auf einer Geraden (Details: moving_sources.py)
MOVING_PROB = 0.5                # Anteil bewegter Samples (nur wenn keine festen Bedingungen)
MOVING_SPEED_RANGE = (0.12, 0.4)  # m/s (NBSS CHiME3-Moving: 0.12-0.4)
MOVING_STEP_M = 0.05             # Positionsabstand zwischen zwei RIRs entlang der Bahn
SHORT_UTT_MAX_S = 4.0            # Pool-Filter fuer Conversation-Turns (manifest duration_s)

# Jede Szene hat mind. einen Dauerhintergrund ("bed": SONYC/DEMAND). Der erste
# Hintergrund wird immer aus den beds gezogen, die uebrigen (bed ODER event) frei.
REQUIRE_BED = True

# Diffuses Hintergrundfeld: der erste ("primaere") bed kommt nicht von EINER
# Position, sondern von K gegenseitig dekorrelierten Kopien auf einem Ring um das
# Array (siehe audio_prep.decorrelated_copies). Weitere Hintergruende = Punktquellen.
DIFFUSE_PROB = 0.0                    # Default fuer Zufallsmodus; pro Split ueberschreibbar
DIFFUSE_N_SOURCES_RANGE = (8, 17)     # exklusive obere Grenze -> 8..16 Quellen
DIFFUSE_DIST_RANGE = (4.0, 12.0)      # m

# Reflektierende Wand: eine der vier Seitenwaende reflektiert, das Array steht
# WALL_DIST_RANGE vor ihr (statt in der Raummitte); alle Quellen liegen auf der
# Array-Seite. Untergrenze: Sprecher (<= SPEECH_DIST_RANGE[1]) und ihre Bahnen
# muessen vor der Wand bleiben.
WALL_PROB = 0.0
WALL_SIDES = ("east", "west", "north", "south")
WALL_DIST_RANGE = (3.5, 8.0)          # m, Abstand Array -> Wand
WALL_ABSORPTION_RANGE = (0.03, 0.20)  # Energie-Absorption (glatte Fassade ... rauer/teilabsorbierend)
WALL_MARGIN_M = 0.5                   # Mindestabstand der Quellen zur Wand (siehe wall_local_limit)

N_SAMPLES = {"train": 16000, "val": 320, "test": 320,
             # Stress-Sets: gleiche 320 Szenen wie "test" (gleiche Seeds), nur diffus
             # und/oder mit Wand -> gepaarter Vergleich je Sample moeglich
             "test_diffuse": 320, "test_wall": 320, "test_diffuse_wall": 320}

# Faktorielles Design fuer Val/Test: jede Bedingung kommt gleich oft vor
# (Sample i bekommt Bedingung i % Anzahl_Bedingungen), statt per Zufall.
# Anzahl Hintergrundquellen: je Stufe (min, max_exklusiv) wie N_BG_SOURCES_RANGE.
# Stufe (1, 2) streichen -> nur Szenen mit mehreren Hintergruenden.
BALANCED_BG_LEVELS = [(1, 2), (2, 3), (3, 4), (4, 5)]    # genau 1, 2 bzw. 3 Quellen + 4

BALANCED_CONDITIONS = [{"conversation": conv, "n_bg": bg}
                       for conv in (False, True) for bg in BALANCED_BG_LEVELS]

# Val/Test zusaetzlich mit "moving" faktoriell: 2 (Einzel/Gespraech) x 3 (Quellen)
# x 2 (statisch/bewegt) = 12 Bedingungen; erste Haelfte statisch, zweite bewegt.
# N_SAMPLES fuer val/test am besten ein Vielfaches von 12 (300 = 25 pro Bedingung).
BALANCED_CONDITIONS_MOVING = [{**c, "moving": m} for m in (False, True)
                              for c in BALANCED_CONDITIONS]

# Parameter PRO SPLIT. Was hier nicht steht, kommt aus den globalen Werten oben
# (SNR_RANGE_DB, N_BG_SOURCES_RANGE, CONVERSATION_PROB, CORPUS_WEIGHTS).
# Moegliche Keys: snr_range_db, n_bg_sources_range, conversation_prob,
# corpus_weights, conditions (Liste wie BALANCED_CONDITIONS; hat Vorrang vor
# conversation_prob und n_bg_sources_range).
SPLIT_OVERRIDES = {
    "train": {"diffuse_prob": 0.3},                # natuerlicher Mix; 30 % diffuse beds, KEINE Wand
    "val":   {"conditions": BALANCED_CONDITIONS_MOVING, "diffuse_prob": 0.3},  # wie train verteilt
    "test":  {"conditions": BALANCED_CONDITIONS_MOVING},          # Referenz: punktfoermig, ohne Wand
    "test_diffuse":      {"conditions": BALANCED_CONDITIONS_MOVING, "diffuse_prob": 1.0},
    "test_wall":         {"conditions": BALANCED_CONDITIONS_MOVING, "wall_prob": 1.0},
    "test_diffuse_wall": {"conditions": BALANCED_CONDITIONS_MOVING, "diffuse_prob": 1.0,
                          "wall_prob": 1.0},
}
# Stress-Sets ziehen aus den Pools des "test"-Splits und verwenden dieselben Seeds
# wie test (Sample i = dieselbe Szene, nur diffus/mit Wand).
EVAL_SET_POOL = {"test_diffuse": "test", "test_wall": "test", "test_diffuse_wall": "test"}

# SNR-Sweep: gleiche Szenen wie "test" (gleiche Seeds, Pool "test"), nur mit
# festem SNR. Referenz-Bedingungen: punktfoermig, ohne Wand.
SNR_SWEEP_DB = (-10, -5, 0, 5, 10, 15, 20) # -> -10 und 20 als Extrapolationspunkte, nicht im Training enthalten
SNR_SWEEP_N = 400          # Vielfaches von 16 -> 25 Samples pro Bedingung

def snr_set_name(snr_db):
    return f"test_snr_{'m' if snr_db < 0 else ''}{abs(snr_db)}"

for _snr in SNR_SWEEP_DB:
    _n = snr_set_name(_snr)
    N_SAMPLES[_n] = SNR_SWEEP_N
    SPLIT_OVERRIDES[_n] = {"conditions": BALANCED_CONDITIONS_MOVING,
                           "snr_range_db": (float(_snr), float(_snr))}
    EVAL_SET_POOL[_n] = "test"

CORPUS_BATCH = "v2_librispeech_sonyc_demand_idmt"
GLOBAL_SEED = 42
OUT_DIR = "dataset_out"


# Alle Quellen muessen im Raum liegen (0 < z < Raumhoehe), sonst bricht
# pyroomacoustics mitten im Lauf ab.
_max_h = max([SOURCE_HEIGHT] + [hi for _, hi in CATEGORY_HEIGHT_RANGES.values()])
assert _max_h < ROOM_DIM[2], (
    f"Hoechste Quellhoehe {_max_h} m >= Raumhoehe {ROOM_DIM[2]} m -- "
    f"ROOM_DIM[2] erhoehen oder CATEGORY_HEIGHT_RANGES verkleinern."
)
# Wand: Sprecher (und ihre Bahnen) muessen sicher vor der Wand liegen.
assert WALL_DIST_RANGE[0] - WALL_MARGIN_M >= SPEECH_DIST_RANGE[1], (
    "WALL_DIST_RANGE[0] zu klein: Sprecher koennten hinter der Wand landen."
)
# Raum muss auch von der Wand aus weit genug in die andere Richtung reichen.
assert ROOM_DIM[0] - WALL_DIST_RANGE[1] > 20.0 and ROOM_DIM[1] - WALL_DIST_RANGE[1] > 20.0, (
    "ROOM_DIM zu klein fuer Wand + groesste Hintergrund-Abstaende (20 m)."
)


# MIKROFON-GEOMETRIE (ReSpeaker XVF3800)
MIC_LOCS_TEMPLATE = np.c_[
    [0.033, -0.033, MIC_HEIGHT],
    [0.033,  0.033, MIC_HEIGHT],
    [-0.033,  0.033, MIC_HEIGHT],
    [-0.033, -0.033, MIC_HEIGHT],
]



def sample_seed(base_seed, sample_id):
    """Deterministischer Seed pro Sample, stabil ueber Prozessstarts und
    Rechner hinweg (Pythons hash() ist pro Start randomisiert). Unabhaengig
    von der Reihenfolge, daher auch bei paralleler Generierung reproduzierbar."""
    digest = hashlib.sha256(f"{base_seed}:{sample_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1   # 63 Bit, passt in int64


# AUDIO-LADEN MIT CACHE (vermeidet wiederholtes Disk-I/O fuer dieselbe Datei)
@lru_cache(maxsize=512)
def _load_raw(path_str, sr):
    sig, _ = librosa.load(path_str, sr=sr, mono=True)
    return sig.astype(np.float32)


def load_speech_entry(entry, rng, conversation=False):
    raw = _load_raw(entry["file"], TARGET_SR)
    if conversation:
        # kein Crop/Pad hier -- bei <=SHORT_UTT_MAX_S langen Turns + Gap
        # passt die Summe ohnehin in TARGET_LEN; finales Cropping macht simulate()
        return {**entry, "signal": raw}
    prepped = audio_prep.prepare_speech(raw, TARGET_LEN)
    return {**entry, "signal": prepped}


def load_background_entry(entry, rng):
    raw = _load_raw(entry["file"], TARGET_SR)
    if entry.get("clip_type", "bed") == "event":
        prepped, onset = audio_prep.prepare_event(
            raw, TARGET_LEN, rng,
            fade_len=int(EVENT_FADE_SEC * TARGET_SR), ref_rms=BG_REF_RMS,
        )
        return {**entry, "signal": prepped, "onset_s": onset / TARGET_SR}
    prepped = audio_prep.prepare_background(raw, TARGET_LEN, rng, ref_rms=BG_REF_RMS)
    return {**entry, "signal": prepped, "onset_s": 0.0}


def sample_background_indices(by_corpus, n, rng, weights=None):
    """Zieht n verschiedene Hintergrund-Indizes, Korpus gewichtet (weights bzw.
    CORPUS_WEIGHTS), innerhalb des Korpus gleichverteilt.
    by_corpus: dict corpus -> Liste von Indizes."""
    weights = CORPUS_WEIGHTS if weights is None else weights
    corpora = [c for c in by_corpus if weights.get(c, 0) > 0]
    available = sum(len(by_corpus[c]) for c in corpora)
    n = min(n, available)
    w = np.array([weights[c] for c in corpora], dtype=float)
    w /= w.sum()
    chosen = []
    while len(chosen) < n:
        c = corpora[rng.choice(len(corpora), p=w)]
        j = by_corpus[c][rng.integers(0, len(by_corpus[c]))]
        if j not in chosen:
            chosen.append(j)
    return chosen


def build_conversation_pool(speech_pool):
    """Teilmenge des Speech-Pools mit Utterances <= SHORT_UTT_MAX_S, damit
    2 Turns + Gap sicher in TARGET_LEN passen (siehe manifest's duration_s)."""
    return {
        split: [e for e in entries if (e.get("duration_s") or 999) <= SHORT_UTT_MAX_S]
        for split, entries in speech_pool.items()
    }

def load_sonyc_sensor_map(annotations_csv_path):
    # Ich gehe davon aus, dass deine Annotations-CSV eine Spalte "sensor_id" hat
    # (bei SONYC-UST v2 ist das meines Wissens so, bitte pruefen).
    df = pd.read_csv(annotations_csv_path, usecols=["audio_filename", "sensor_id"])
    return dict(zip(df["audio_filename"], df["sensor_id"]))


def carve_scad_holdout(pool, sensor_map, n_splits=2, seed=42,
                       out_json="scad_holdout_files.json"):
    """Verschiebt ~1/n_splits der SCAD-tauglichen SONYC-Train-Eintraege nach
    pool['scad_holdout'] (stratifiziert nach Label, gruppiert nach Sensor)."""
    train = pool["train"]
    idx = [i for i, e in enumerate(train)
           if e["corpus"] == "sonyc" and e["scad_clean_label"] is not None]
    labels = [train[i]["scad_clean_label"] for i in idx]
    names = [Path(train[i]["file"]).name for i in idx]
    groups = [sensor_map.get(n, n) for n in names]  # ohne Sensor: jede Datei eigene Gruppe

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    _, hold_pos = next(sgkf.split(np.zeros(len(idx)), labels, groups))
    hold_idx = {idx[p] for p in hold_pos}

    pool["scad_holdout"] = [train[i] for i in sorted(hold_idx)]
    pool["train"] = [e for i, e in enumerate(train) if i not in hold_idx]

    # Reproduzierbarkeit: Liste der Holdout-Dateien festhalten
    with open(out_json, "w") as f:
        json.dump(sorted(Path(e["file"]).name for e in pool["scad_holdout"]), f, indent=1)

    print(f"SCAD-Holdout: {len(pool['scad_holdout'])} Dateien, "
          f"Train-Pool danach: {len(pool['train'])}")
    print(pd.Series([e["scad_clean_label"] for e in pool["scad_holdout"]]).value_counts())
    return pool


# 4) POOLS AUFBAUEN (einmalig, Split-Zuordnung passiert HIER)
def build_pools():
    speech_pool = build_speech_pool_from_manifests(LIBRISPEECH_MANIFESTS)
    conversation_pool = build_conversation_pool(speech_pool)
 
    sonyc_category_map = None
    sonyc_split_map = None
    scad_clean_map = None
    if Path(SONYC_ANNOTATIONS_CSV).exists():
        # Breite Kategorie fuers Training -- schliesst Stimme-Dateien aus
        # (Bugfix, siehe splitting.load_sonyc_category_map), behaelt aber
        # "mixed"/"unknown" statt sie zu verwerfen -> maximale Pool-Groesse.
        sonyc_category_map = load_sonyc_category_map(SONYC_ANNOTATIONS_CSV)
        # Offizieller SONYC-UST-Split (train / validate -> val / test) statt Hash
        sonyc_split_map = load_sonyc_split_map(SONYC_ANNOTATIONS_CSV)
 
        # ZUSAETZLICH, nicht stattdessen: strenge Einzel-Kategorie nur fuer
        # die spaetere SCAD-Evaluationsteilmenge (siehe scad_clean_label
        # in build_background_pool).
        if Path(SONYC_LABELMAP_XLSX).exists():
            from sonyc_selection import select_clean_sonyc_labels
            scad_clean_map = select_clean_sonyc_labels(
                SONYC_ANNOTATIONS_CSV, SONYC_LABELMAP_XLSX
            )
            print(f"SCAD-taugliche Dateien (eindeutige Einzelkategorie): "
                  f"{len(scad_clean_map)}/{len(SONYC_FILES)}")
    else:
        print(f"WARNUNG: {SONYC_ANNOTATIONS_CSV} fehlt -> SONYC OHNE Stimme-Ausschluss "
              f"und OHNE offiziellen Split (Hash-Fallback)!")
 
    background_files_with_corpus = [(str(f), "sonyc") for f in SONYC_FILES]
    
    demand_pool = None
    if Path(DEMAND_MANIFEST).exists():
        demand_pool = load_demand_entries(DEMAND_MANIFEST)
        print("DEMAND-Segmente (nach Ausschluss):",
              {s: len(v) for s, v in demand_pool.items()})
    else:
        print(f"WARNUNG: {DEMAND_MANIFEST} fehlt -> DEMAND wird NICHT verwendet.")
    idmt_pool = None
    if Path(IDMT_MANIFEST).exists():
        idmt_pool = load_idmt_entries(IDMT_MANIFEST)
        print("IDMT-Eintraege (nach Ausschluss):",
              {s: len(v) for s, v in idmt_pool.items()})
    background_pool = build_background_pool(
        background_files_with_corpus, sonyc_category_map, scad_clean_map,
        idmt_pool=idmt_pool, demand_pool=demand_pool, sonyc_split_map=sonyc_split_map,
    )

    sensor_map = load_sonyc_sensor_map(SONYC_ANNOTATIONS_CSV)
    background_pool = carve_scad_holdout(background_pool, sensor_map, n_splits=3, seed=42)
 
    for split in ("train", "val", "test", "scad_holdout"):
        n_scad = sum(1 for e in background_pool[split] if e["scad_clean_label"])
        print(f"[{split}] Sprecher-Dateien: {len(speech_pool[split])} "
              f"(davon {len(conversation_pool[split])} <= {SHORT_UTT_MAX_S}s fuer Conversation), "
              f"Hintergrund-Dateien: {len(background_pool[split])} "
              f"(davon {n_scad} SCAD-tauglich)")
 
    return speech_pool, conversation_pool, background_pool


# 5) GENERIERUNGS-LOOP FUER EINEN SPLIT
def split_config(split):
    """Globale Defaults + SPLIT_OVERRIDES[split] (inkl. CLI-Overrides, die in
    SPLIT_OVERRIDES eingetragen wurden)."""
    cfg = {
        "snr_range_db": SNR_RANGE_DB,
        "n_bg_sources_range": N_BG_SOURCES_RANGE,
        "conversation_prob": CONVERSATION_PROB,
        "moving_prob": MOVING_PROB,
        "diffuse_prob": DIFFUSE_PROB,
        "wall_prob": WALL_PROB,
        "corpus_weights": CORPUS_WEIGHTS,
        "conditions": None,
    }
    cfg.update(SPLIT_OVERRIDES.get(split, {}))
    return cfg


def generate_split(split, n_samples, speech_entries, conversation_entries,
                    background_entries, base_seed, overwrite=False, out_name=None,rotation_check=False):
    """split = Pool-/Seed-Name (train/val/test); out_name = Name der Ausgabe und
    der Konfiguration (Standard: split). Stress-Sets: split="test", out_name="test_wall"."""
    name = out_name or split
    if len(speech_entries) == 0 or len(background_entries) == 0:
        print(f"[{split}] uebersprungen -- Pool leer (Sprache oder Hintergrund).")
        return
    if len(conversation_entries) < 2:
        print(f"[{split}] Warnung: Conversation-Pool hat nur {len(conversation_entries)} "
              f"Utterance(n) <= {SHORT_UTT_MAX_S}s -- Conversation-Szenen werden uebersprungen.")

    cfg = split_config(name)
    shown = {k: v for k, v in cfg.items() if k != "conditions"}
    if cfg["conditions"]:                       # feste Bedingungen haben Vorrang vor diesen beiden
        shown.pop("conversation_prob"); shown.pop("n_bg_sources_range")
    print(f"[{split}] Parameter: {shown}, "
          f"Bedingungen: {len(cfg['conditions']) if cfg['conditions'] else 'zufaellig (Wahrscheinlichkeiten)'}")
    if cfg["conditions"] and any(c["conversation"] for c in cfg["conditions"]) \
            and len(conversation_entries) < 2:
        print(f"[{split}] Warnung: Gespraechs-Bedingungen gewaehlt, aber Conversation-Pool "
              f"zu klein -> diese Samples werden Einzelsprecher-Szenen.")

    out_audio_dir = Path(OUT_DIR) / name
    rot_dirs = [Path(OUT_DIR) / f"rot{k}" / name for k in range(4)]
    meta_path = Path(OUT_DIR) / f"{name}_metadata.jsonl"
    # save_metadata() HAENGT an. Ohne diese Pruefung entstuenden bei einem
    # erneuten Lauf doppelte Metadaten-Zeilen.
    if meta_path.exists() or out_audio_dir.exists():
        if not overwrite:
            raise SystemExit(f"[{split}] {meta_path} bzw. {out_audio_dir} existiert schon. "
                             f"Mit --overwrite wird dieser Split geloescht und neu erzeugt.")
        meta_path.unlink(missing_ok=True)
        shutil.rmtree(out_audio_dir, ignore_errors=True)
    n_clipped = 0
    n_moving = 0

    by_corpus = {}
    for idx, e in enumerate(background_entries):
        by_corpus.setdefault(e["corpus"], []).append(idx)
    bed_by_corpus = {}
    for idx, e in enumerate(background_entries):
        if e.get("clip_type", "bed") == "bed":
            bed_by_corpus.setdefault(e["corpus"], []).append(idx)
    if REQUIRE_BED and not bed_by_corpus:
        raise SystemExit(f"[{name}] REQUIRE_BED, aber der Hintergrund-Pool enthaelt keine beds.")

    for i in range(n_samples):
        sample_id = f"{name}_{i:06d}"
        seed_id = f"{split}_{i:06d}"       # Seeds nach Pool-Split -> Stress-Sets = gepaarte Szenen
        seed = sample_seed(base_seed, seed_id)
        rng = np.random.default_rng(seed)
        # eigene Generatoren fuer Bewegung / diffuses Feld / Wand: aendern nichts an der
        # restlichen Szene (gleicher Seed -> gleiche Sprecher, Hintergruende, SNR)
        rng_move = np.random.default_rng(sample_seed(base_seed, seed_id + ":move"))
        rng_diff = np.random.default_rng(sample_seed(base_seed, seed_id + ":diffuse"))
        rng_wall = np.random.default_rng(sample_seed(base_seed, seed_id + ":wall"))

        # Bedingung dieses Samples: festes Design (Sample i -> Bedingung i % n),
        # sonst zufaellig ueber conversation_prob / n_bg_sources_range
        cond = cfg["conditions"][i % len(cfg["conditions"])] if cfg["conditions"] else {}
        bg_range = cond.get("n_bg", cfg["n_bg_sources_range"])
        is_moving = bool(cond["moving"]) if "moving" in cond \
            else bool(rng_move.random() < cfg["moving_prob"])
        is_diffuse = bool(cond["diffuse"]) if "diffuse" in cond \
            else bool(rng_diff.random() < cfg["diffuse_prob"])
        is_wall = bool(cond["wall"]) if "wall" in cond \
            else bool(rng_wall.random() < cfg["wall_prob"])
        wall = None
        if is_wall:
            wall = {"side": str(rng_wall.choice(WALL_SIDES)),
                    "distance": float(rng_wall.uniform(*WALL_DIST_RANGE)),
                    "absorption": float(rng_wall.uniform(*WALL_ABSORPTION_RANGE))}
        wall_limit = ir.wall_local_limit(wall, margin=WALL_MARGIN_M)

        # 2 Sprecher/Positionen, je 1 Turn (nicht mehr -- siehe Poolgroessen-Check oben)
        want_conv = cond["conversation"] if "conversation" in cond \
            else (rng.random() < cfg["conversation_prob"])
        is_conversation = len(conversation_entries) >= 2 and bool(want_conv)

        if is_conversation:
            turn_idx = rng.choice(len(conversation_entries), size=2, replace=False)
            speech_entries_for_scene = [
                load_speech_entry(conversation_entries[j], rng, conversation=True)
                for j in turn_idx
            ]
            speech_entry = None
        else:
            speech_raw = speech_entries[rng.integers(0, len(speech_entries))]
            speech_entry = load_speech_entry(speech_raw, rng)
            speech_entries_for_scene = None

        # Kandidaten fuer Hintergrund vorbereiten (Signal wird erst hier geladen)
        n_candidates = min(len(background_entries), max(bg_range) + 2)
        candidate_idx = []
        if REQUIRE_BED:      # mind. ein bed unter den Kandidaten (generate_scene waehlt daraus den ersten)
            candidate_idx = sample_background_indices(bed_by_corpus, 1, rng,
                                                      weights=cfg["corpus_weights"])
        more = sample_background_indices(by_corpus, n_candidates, rng,
                                         weights=cfg["corpus_weights"])
        candidate_idx += [j for j in more if j not in candidate_idx][:n_candidates - len(candidate_idx)]
        bg_candidates = [load_background_entry(background_entries[j], rng) for j in candidate_idx]

        sources = ir.generate_scene(
            speech_entry=speech_entry,
            speech_entries=speech_entries_for_scene,
            background_entries=bg_candidates,
            speech_dist_range=SPEECH_DIST_RANGE,
            n_bg_sources_range=bg_range,
            mic_height=MIC_HEIGHT,
            source_height=SOURCE_HEIGHT,
            rng=rng,
            default_bg_dist_range=DEFAULT_BG_DIST_RANGE,
            simulate_conversation=is_conversation,
            n_conversation_positions=N_CONVERSATION_POSITIONS,
            fs=TARGET_SR,
            target_len_s=TARGET_LEN_SEC,
            moving=is_moving,
            move_rng=rng_move,
            speed_range=MOVING_SPEED_RANGE,
            require_bed=REQUIRE_BED,
            diffuse_bed=is_diffuse,
            diffuse_rng=rng_diff,
            n_diffuse_range=DIFFUSE_N_SOURCES_RANGE,
            diffuse_dist_range=DIFFUSE_DIST_RANGE,
            wall_limit=wall_limit,
        )
        n_moving += any(s["velocity"] is not None for s in sources)

        floor_material = rng.choice(list(FLOOR_MATERIALS.values()))
        room = ir.initialize_room(
            room_dim=ROOM_DIM,
            fs=TARGET_SR,
            # nur statische Quellen in den Raum; bewegte rendert ir.simulate()
            sound_sources=[(s["pos"], s["signal"], s["delay"]) for s in sources
                           if s["velocity"] is None],
            mic_locations=MIC_LOCS_TEMPLATE,
            floor_material=floor_material,
            wall=wall,
        )

        target_snr_db = rng.uniform(*cfg["snr_range_db"])
        mixture, speech_target, background_target, achieved_snr_db, peaks, exceeds = ir.simulate(
            room, sources, target_snr_db=target_snr_db, ref_mic_idx=0, target_len=TARGET_LEN,
            moving_step_m=MOVING_STEP_M, return_all_channels=rotation_check,
        )

        if exceeds:
            n_clipped += 1

        if rotation_check:
            for k, p in enumerate(PERMS):
                audio_prep.save_sample(sample_id, mixture[p], speech_target[p[0]],
                                    background_target[p[0]], rot_dirs[k], TARGET_SR)
            continue          # keine Metadaten nötig, der Loader kommt ohne aus

        output_paths = audio_prep.save_sample(
            sample_id, mixture, speech_target, background_target, out_audio_dir, TARGET_SR
        )

        metadata.save_metadata(
            out_dir=OUT_DIR,
            split=name,
            sample_id=sample_id,
            room_dim=ROOM_DIM,
            floor_absorption=floor_material.energy_absorption,
            fs=TARGET_SR,
            target_len=TARGET_LEN,
            target_snr_db=target_snr_db,
            achieved_snr_db=achieved_snr_db,
            peaks=peaks,
            exceeds_unit_range=exceeds,
            sources=sources,
            output_paths=output_paths,
            corpus_batch=CORPUS_BATCH,
            seed=seed,
            wall=wall,
        )

        if (i + 1) % 100 == 0:
            print(f"[{split}] {i + 1}/{n_samples} Samples erzeugt "
                  f"({n_clipped} mit Peak > 1.0 bisher, {n_moving} bewegt)")

    print(f"[{split}] fertig: {n_samples} Samples, {n_clipped} davon mit Peak > 1.0, "
          f"{n_moving} mit bewegten Sprechern")


def write_config_snapshot(args, speech_pool, conversation_pool, background_pool, n_by_split):
    """Haelt die Einstellungen dieses Laufs fest (OUT_DIR/dataset_config_<splits>.json),
    damit spaeter nachvollziehbar bleibt, womit ein Datensatz erzeugt wurde."""
    import json
    snap = {
        "cli_args": vars(args), "corpus_batch": CORPUS_BATCH, "global_seed": GLOBAL_SEED,
        "fs": TARGET_SR, "target_len_sec": TARGET_LEN_SEC, "room_dim": ROOM_DIM,
        "floor_materials": {
            name: metadata._to_jsonable(material.energy_absorption)
            for name, material in FLOOR_MATERIALS.items()
        },
        "mic_locations_template": MIC_LOCS_TEMPLATE.tolist(), "ref_mic_idx": 0,
        "mic_height": MIC_HEIGHT, "source_height": SOURCE_HEIGHT,
        "speech_dist_range": SPEECH_DIST_RANGE, "default_bg_dist_range": DEFAULT_BG_DIST_RANGE,
        "bg_ref_rms": BG_REF_RMS, "event_fade_sec": EVENT_FADE_SEC,
        "moving_speed_range": MOVING_SPEED_RANGE, "moving_step_m": MOVING_STEP_M,
        "require_bed": REQUIRE_BED, "diffuse_n_sources_range": DIFFUSE_N_SOURCES_RANGE,
        "diffuse_dist_range": DIFFUSE_DIST_RANGE, "wall_sides": WALL_SIDES,
        "wall_dist_range": WALL_DIST_RANGE, "wall_absorption_range": WALL_ABSORPTION_RANGE,
        "wall_margin_m": WALL_MARGIN_M, "eval_set_pool": EVAL_SET_POOL,
        "n_conversation_positions": N_CONVERSATION_POSITIONS, "short_utt_max_s": SHORT_UTT_MAX_S,
        "sources": {"librispeech_manifests": LIBRISPEECH_MANIFESTS, "idmt_manifest": IDMT_MANIFEST,
                    "demand_manifest": DEMAND_MANIFEST, "sonyc_annotations": SONYC_ANNOTATIONS_CSV},
        "n_samples": n_by_split,
        "split_config": {s: split_config(s) for s in n_by_split},
        "pool_sizes": {s: {"speech": len(speech_pool[EVAL_SET_POOL.get(s, s)]), "conversation": len(conversation_pool[EVAL_SET_POOL.get(s, s)]),
                           "background": len(background_pool[EVAL_SET_POOL.get(s, s)])} for s in n_by_split},
    }
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    path = Path(OUT_DIR) / f"dataset_config_{'_'.join(n_by_split)}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata._to_jsonable(snap), f, indent=2, ensure_ascii=False)
    print(f"Konfiguration gespeichert: {path}")


def main(argv=None):
    global OUT_DIR
    ap = argparse.ArgumentParser(description="Synthetischen Datensatz erzeugen "
                                 "(alle Splits oder nur ausgewaehlte).")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"],
                    choices=list(N_SAMPLES), help="nur diese Splits/Sets erzeugen "
                    "(Stress-Sets: test_diffuse, test_wall, test_diffuse_wall)")
    ap.add_argument("--out-dir", default=None, help=f"Ausgabeordner (Standard: {OUT_DIR})")
    ap.add_argument("--n-samples", type=int, default=None,
                    help="Anzahl Samples fuer die gewaehlten Splits")
    ap.add_argument("--conversation-prob", type=float, default=None,
                    help="Anteil Gespraechsszenen (ersetzt feste Bedingungen)")
    ap.add_argument("--moving-prob", type=float, default=None,
                    help="Anteil Samples mit bewegten Sprechern, 0 = alles statisch "
                         "(ersetzt feste Bedingungen)")
    ap.add_argument("--diffuse-prob", type=float, default=None,
                    help="Anteil Samples mit diffusem Primaer-bed (ueberschreibt den Split-Wert)")
    ap.add_argument("--wall-prob", type=float, default=None,
                    help="Anteil Samples mit reflektierender Wand (ueberschreibt den Split-Wert)")
    ap.add_argument("--n-bg", nargs=2, type=int, metavar=("MIN", "MAX_EXKL"), default=None,
                    help="Anzahl Hintergrundquellen, z.B. '1 2' = immer genau 1, "
                         "'2 4' = 2 oder 3 (ersetzt feste Bedingungen)")
    ap.add_argument("--no-conditions", action="store_true",
                    help="feste Bedingungen (BALANCED_CONDITIONS) ausschalten, zufaellig mischen")
    ap.add_argument("--overwrite", action="store_true",
                    help="vorhandene Ausgabe der gewaehlten Splits loeschen und neu erzeugen")
    ap.add_argument("--rotation-check", action="store_true",
                    help="Testset in 4 gedrehten Kanalreihenfolgen schreiben (OUT_DIR/rot0..rot3)")
    args = ap.parse_args(argv)

    if args.out_dir:
        OUT_DIR = args.out_dir
    for split in args.splits:
        ov = SPLIT_OVERRIDES.setdefault(split, {})
        if args.conversation_prob is not None:
            ov["conversation_prob"] = args.conversation_prob
        if args.moving_prob is not None:
            ov["moving_prob"] = args.moving_prob
        if args.n_bg is not None:
            ov["n_bg_sources_range"] = tuple(args.n_bg)
        if args.diffuse_prob is not None:
            ov["diffuse_prob"] = args.diffuse_prob
        if args.wall_prob is not None:
            ov["wall_prob"] = args.wall_prob
        if (args.no_conditions or args.conversation_prob is not None
                or args.n_bg is not None or args.moving_prob is not None):
            ov["conditions"] = None

    speech_pool, conversation_pool, background_pool = build_pools()
    write_config_snapshot(args, speech_pool, conversation_pool, background_pool,
                          {s: (args.n_samples or N_SAMPLES[s]) for s in args.splits})

    for split in args.splits:
        t0 = time.time()
        generate_split(
            split=EVAL_SET_POOL.get(split, split),
            out_name=split,
            n_samples=args.n_samples or N_SAMPLES[split],
            speech_entries=speech_pool[EVAL_SET_POOL.get(split, split)],
            conversation_entries=conversation_pool[EVAL_SET_POOL.get(split, split)],
            background_entries=background_pool[EVAL_SET_POOL.get(split, split)],
            base_seed=GLOBAL_SEED,
            overwrite=args.overwrite,
            rotation_check=args.rotation_check,
        )
        print(f"[{split}] Dauer: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()