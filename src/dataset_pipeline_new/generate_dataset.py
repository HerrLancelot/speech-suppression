"""
generate_dataset.py

Orchestriert den kompletten Ablauf:
  Pools aufbauen (Split-Zuordnung) -> pro Split N Szenen ziehen ->
  Raum aufbauen -> simulieren -> speichern -> Metadaten schreiben.

Passe den KONFIGURATIONS-Block unten an deine tatsaechlichen Pfade an,
dann einfach:  python generate_dataset.py
"""

import time
from pathlib import Path
from functools import lru_cache

import numpy as np
import librosa
import pyroomacoustics as pra

import audio_prep
import initialize_room as ir
import metadata
from splitting import build_speech_pool, build_background_pool, load_sonyc_category_map


# ---------------------------------------------------------------------------
# 1) KONFIGURATION -- hier anpassen
# ---------------------------------------------------------------------------

LIBRISPEECH_FILES = list(Path("./ls_sample/audio").glob("*.wav")) 
LIBRISPEECH_MANIFEST = "./ls_sample/manifest.csv"     
SONYC_FILES = list(Path("./noise/sonyc").glob("*.wav"))                    
DEMAND_FILES = list(Path("./noise/demand").glob("*/*.wav"))               
SONYC_ANNOTATIONS_CSV = "./noise/sonyc/annotations.csv"       
SONYC_LABELMAP_XLSX = "./labelmap_sonyc_audioset.xlsx"             

TARGET_SR = 16000
TARGET_LEN_SEC = 10.0
TARGET_LEN = int(TARGET_LEN_SEC * TARGET_SR)

SNR_RANGE_DB = (-5.0, 15.0)
SPEECH_DIST_RANGE = (1.0, 3.0)
DEFAULT_BG_DIST_RANGE = (1.0, 8.0)   # Fallback fuer Kategorie "unknown"
N_BG_SOURCES_RANGE = (1, 4)          # exklusive obere Grenze (rng.integers)

MIC_HEIGHT = 1.2
SOURCE_HEIGHT = 1.6
ROOM_DIM = [50, 50, 4]               # gross genug fuer den groessten geplanten bg-Abstand
FLOOR_MATERIAL = pra.Material("rough_concrete")  # literaturbasiert waehlen/anpassen

N_SAMPLES = {"train": 2000, "val": 300, "test": 300}
CORPUS_BATCH = "v1_librispeech_sonyc_demand"
GLOBAL_SEED = 42
OUT_DIR = "dataset_out"


# MIKROFON-GEOMETRIE (ReSpeaker XVF3800)
MIC_LOCS_TEMPLATE = np.c_[
    [0.033, -0.033, MIC_HEIGHT],
    [0.033,  0.033, MIC_HEIGHT],
    [-0.033,  0.033, MIC_HEIGHT],
    [-0.033, -0.033, MIC_HEIGHT],
]



# AUDIO-LADEN MIT CACHE (vermeidet wiederholtes Disk-I/O fuer dieselbe Datei)
@lru_cache(maxsize=512)
def _load_raw(path_str, sr):
    sig, _ = librosa.load(path_str, sr=sr, mono=True)
    return sig.astype(np.float32)


def load_speech_entry(entry, rng):
    raw = _load_raw(entry["file"], TARGET_SR)
    prepped = audio_prep.prepare_speech(raw, TARGET_LEN)
    return {**entry, "signal": prepped}


def load_background_entry(entry, rng):
    raw = _load_raw(entry["file"], TARGET_SR)
    prepped = audio_prep.prepare_background(raw, TARGET_LEN, rng)
    return {**entry, "signal": prepped}


# 4) POOLS AUFBAUEN (einmalig, Split-Zuordnung passiert HIER)
def build_pools():
    speech_pool = build_speech_pool(
        [str(f) for f in LIBRISPEECH_FILES], manifest_csv=LIBRISPEECH_MANIFEST
    )
 
    sonyc_category_map = None
    scad_clean_map = None
    if Path(SONYC_ANNOTATIONS_CSV).exists():
        # Breite Kategorie fuers Training -- schliesst Stimme-Dateien aus
        # (Bugfix, siehe splitting.load_sonyc_category_map), behaelt aber
        # "mixed"/"unknown" statt sie zu verwerfen -> maximale Pool-Groesse.
        sonyc_category_map = load_sonyc_category_map(SONYC_ANNOTATIONS_CSV)
 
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
 
    background_files_with_corpus = (
        [(str(f), "sonyc") for f in SONYC_FILES]
        + [(str(f), "demand") for f in DEMAND_FILES]
    )
    background_pool = build_background_pool(
        background_files_with_corpus, sonyc_category_map, scad_clean_map
    )
 
    for split in ("train", "val", "test"):
        n_scad = sum(1 for e in background_pool[split] if e["scad_clean_label"])
        print(f"[{split}] Sprecher-Dateien: {len(speech_pool[split])}, "
              f"Hintergrund-Dateien: {len(background_pool[split])} "
              f"(davon {n_scad} SCAD-tauglich)")
 
    return speech_pool, background_pool


# 5) GENERIERUNGS-LOOP FUER EINEN SPLIT
def generate_split(split, n_samples, speech_entries, background_entries, base_seed):
    if len(speech_entries) == 0 or len(background_entries) == 0:
        print(f"[{split}] uebersprungen -- Pool leer (Sprache oder Hintergrund).")
        return

    out_audio_dir = Path(OUT_DIR) / split
    n_clipped = 0

    for i in range(n_samples):
        sample_id = f"{split}_{i:06d}"
        rng = np.random.default_rng(base_seed + hash(sample_id) % (2**31))

        speech_raw = speech_entries[rng.integers(0, len(speech_entries))]
        speech_entry = load_speech_entry(speech_raw, rng)

        # Kandidaten fuer Hintergrund vorbereiten (Signal wird erst hier geladen)
        n_candidates = min(len(background_entries), max(N_BG_SOURCES_RANGE) + 2)
        candidate_idx = rng.choice(len(background_entries), size=n_candidates, replace=False)
        bg_candidates = [load_background_entry(background_entries[j], rng) for j in candidate_idx]

        sources = ir.generate_scene(
            speech_entry=speech_entry,
            background_entries=bg_candidates,
            speech_dist_range=SPEECH_DIST_RANGE,
            n_bg_sources_range=N_BG_SOURCES_RANGE,
            mic_height=MIC_HEIGHT,
            source_height=SOURCE_HEIGHT,
            rng=rng,
            default_bg_dist_range=DEFAULT_BG_DIST_RANGE,
        )

        room = ir.initialize_room(
            room_dim=ROOM_DIM,
            fs=TARGET_SR,
            sound_sources=[(s["pos"], s["signal"], s["delay"]) for s in sources],
            mic_locations=MIC_LOCS_TEMPLATE,
            floor_material=FLOOR_MATERIAL,
        )

        target_snr_db = rng.uniform(*SNR_RANGE_DB)
        mixture, speech_target, background_target, achieved_snr_db, peaks, exceeds = ir.simulate(
            room, sources, target_snr_db=target_snr_db, ref_mic_idx=0, target_len=TARGET_LEN
        )

        if exceeds:
            n_clipped += 1

        output_paths = audio_prep.save_sample(
            sample_id, mixture, speech_target, background_target, out_audio_dir, TARGET_SR
        )

        metadata.save_metadata(
            out_dir=OUT_DIR,
            split=split,
            sample_id=sample_id,
            room_dim=ROOM_DIM,
            floor_absorption=FLOOR_MATERIAL.energy_absorption,
            fs=TARGET_SR,
            target_len=TARGET_LEN,
            target_snr_db=target_snr_db,
            achieved_snr_db=achieved_snr_db,
            peaks=peaks,
            exceeds_unit_range=exceeds,
            sources=sources,
            output_paths=output_paths,
            corpus_batch=CORPUS_BATCH,
            seed=int(base_seed + hash(sample_id) % (2**31)),
        )

        if (i + 1) % 100 == 0:
            print(f"[{split}] {i + 1}/{n_samples} Samples erzeugt "
                  f"({n_clipped} mit Peak > 1.0 bisher)")

    print(f"[{split}] fertig: {n_samples} Samples, {n_clipped} davon mit Peak > 1.0")


def main():
    speech_pool, background_pool = build_pools()

    for split in ("train", "val", "test"):
        t0 = time.time()
        generate_split(
            split=split,
            n_samples=N_SAMPLES[split],
            speech_entries=speech_pool[split],
            background_entries=background_pool[split],
            base_seed=GLOBAL_SEED,
        )
        print(f"[{split}] Dauer: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
