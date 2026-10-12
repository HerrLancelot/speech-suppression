"""
splitting.py

Deterministischer Train/Val/Test-Split auf Ebene der Rohquellen
(Sprecher-ID / Hintergrund-Datei), unabhaengig von der Anzahl der
spaeter daraus generierten synthetischen Samples. Ausserdem: Auflösung
von Hintergrund-Kategorien (SONYC-Annotationen / DEMAND-Ordnername)
fuer die kategorieabhaengigen Abstandsbereiche.

- load_sonyc_category_map() erwartet eine annotations.csv mit einer
  Spalte "audio_filename" und mehreren Kategorie-Praesenz-Spalten
  (SONYC-UST-Schema). Die Spaltennamen koennen je nach heruntergeladener
  Version leicht variieren -- einmal `head -1 annotations.csv` pruefen
  und CATEGORY_COLUMNS unten anpassen.
"""

import hashlib
import csv
from pathlib import Path


def assign_split(identifier, train_frac=0.8, val_frac=0.1):
    h = int(hashlib.md5(identifier.encode()).hexdigest(), 16)
    frac = (h % 10000) / 10000
    if frac < train_frac:
        return "train"
    elif frac < train_frac + val_frac:
        return "val"
    else:
        return "test"


def extract_speaker_id(file_path):
    """Erste Komponente des Dateinamens vor '_' oder '-' als Sprecher-ID."""
    stem = Path(file_path).stem
    for sep in ("_", "-"):
        if sep in stem:
            return stem.split(sep)[0]
    return stem


def build_speech_pool(speech_files, manifest_csv=None):
    """
    speech_files: Liste von Dateipfaden.
    Rueckgabe: dict split -> Liste von {"file":, "speaker_id":}
    """
    manifest_by_file = {}
    if manifest_csv is not None and Path(manifest_csv).exists():
        with open(manifest_csv, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                manifest_by_file[row["file"]] = row
 
    pool = {"train": [], "val": [], "test": []}
    for f in speech_files:
        spk = extract_speaker_id(f)
        split = assign_split(f"speaker_{spk}")
        row = manifest_by_file.get(f, {})
        duration_s = float(row["duration_s"]) if row.get("duration_s") else None
        pool[split].append({
            "file": f,
            "speaker_id": spk,
            "duration_s": duration_s,         # None, falls kein Manifest/Eintrag
            "text": row.get("text"),          # None, falls kein Manifest/Eintrag
        })
    return pool


def build_speech_pool_from_manifests(manifest_by_split):
    """
    Wie build_speech_pool(), aber fuer Korpora mit BEREITS OFFIZIELL
    FESTGELEGTEM, sprecherdisjunktem Split (z.B. LibriSpeech
    train-clean-100/dev-clean/test-clean). Der Split wird direkt aus der
    Manifest-Zuordnung uebernommen statt per assign_split()-Hash neu
    vergeben zu werden -- ein Resplit per Hash wuerde die Sprecher-
    Disjunktheit zerstoeren und Leakage zwischen Train/Test riskieren.

    manifest_by_split: dict split -> Pfad zu manifest.csv (Spalten: file,
        speaker_id, duration_s, text -- wie von build_librispeech_manifest.py
        erzeugt, je EIN Manifest pro offiziellem LibriSpeech-Split-Ordner).
    Rueckgabe: dict split -> Liste von {"file", "speaker_id", "duration_s", "text"}.
    """
    pool = {"train": [], "val": [], "test": []}
    for split, manifest_csv in manifest_by_split.items():
        if manifest_csv is None or not Path(manifest_csv).exists():
            continue
        with open(manifest_csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                pool[split].append({
                    "file": row["file"],
                    "speaker_id": row["speaker_id"],
                    "duration_s": float(row["duration_s"]) if row.get("duration_s") else None,
                    "text": row.get("text") or None,
                })
    return pool


DEMAND_FOLDER_TO_CATEGORY = {
    "NPARK": "nature", "NFIELD": "nature", "NRIVER": "nature",
    "TBUS": "traffic", "TCAR": "traffic", "TMETRO": "traffic", "STRAFFIC": "traffic",
    "PSTATION": "public_outdoor", "SPSQUARE": "public_outdoor",
    # bewusst NICHT gemappt (v.a. Innenraum-Kategorien) -> fallen auf "unknown":
    # DKITCHEN, DLIVING, DWASHING, OHALLWAY, OMEETING, OOFFICE, PCAFETER, PRESTO
}

# Anpassen, falls deine annotations.csv andere Spaltennamen hat
# (einmal `head -1 annotations.csv` pruefen).
SONYC_CATEGORY_COLUMNS = {
    "traffic": "1_engine_presence",
    "machinery": "2_machinery-impact_presence",
    "impact": "3_non-machinery-impact_presence",
    "signal": "5_alert-signal_presence",
    "music": "6_music_presence",
    "voice": "7_human-voice_presence",
    "dog": "8_dog_presence",
}


def load_sonyc_category_map(annotations_csv_path):
    """
    Liest annotations.csv und liefert dict: dateiname -> Kategorie.
    Bei mehreren gleichzeitig markierten Kategorien -> "mixed".
    Bei keiner erkannten Kategorie -> "unknown".
    Mehrere Annotator-Zeilen pro Datei werden ODER-verknuepft.
 
    Dateien mit erkannter menschlicher Stimme (irgendein
    Annotator markiert Stimme, egal ob allein oder zusammen mit anderen
    Kategorien) werden HART ausgeschlossen 
    """
    presence = {}       # filename -> set(kategorien, ohne "voice")
    has_voice = {}       # filename -> bool
    with open(annotations_csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fname = row.get("audio_filename")
            if fname is None:
                continue
            tags = presence.setdefault(fname, set())
            has_voice.setdefault(fname, False)
            for cat, col in SONYC_CATEGORY_COLUMNS.items():
                if cat == "voice":
                    if row.get(col) == "1":
                        has_voice[fname] = True
                    continue
                if row.get(col) == "1":
                    tags.add(cat)
 
    category_map = {}
    for fname, tags in presence.items():
        if has_voice[fname]:
            continue  # Stimme erkannt -> Datei fliegt komplett raus, keine Ausnahme
        if len(tags) == 0:
            category_map[fname] = "unknown"
        elif len(tags) == 1:
            category_map[fname] = next(iter(tags))
        else:
            category_map[fname] = "mixed"
    return category_map


def resolve_category(file_path, corpus_name, sonyc_category_map=None):
    """Einheitlicher Einstiegspunkt zur Kategorie-Bestimmung, mit Fallback."""
    if corpus_name == "sonyc" and sonyc_category_map is not None:
        return sonyc_category_map.get(Path(file_path).name, "unknown")
    elif corpus_name == "demand":
        folder = Path(file_path).parent.name
        return DEMAND_FOLDER_TO_CATEGORY.get(folder, "unknown")
    return "unknown"


# Komplett eigener Aufnahmeort, in der offiziellen Zuordnung ausschliesslich
# "none"/"train" (nie "test") -- sauberer Val-Abzweig ohne das offizielle
# Test-Set anzutasten. Siehe Docstring von resolve_idmt_split().
IDMT_VAL_LOCATIONS = {"Fraunhofer-IDMT"}


def resolve_idmt_split(location, official_split, location_default=None):
    """
    official_split: "train", "test" oder "none" (nicht in den offiziellen
    Listen, vermutlich v.a. die -BG.wav-Clips).
    - "test" bleibt IMMER "test": das offizielle Benchmark-Set wird nie
      angetastet.
    - Alles andere an einer Location in IDMT_VAL_LOCATIONS wird "val"
      (ganzer Ort, inkl. "none"-Clips -> keine Leakage ueber Hintergrund).
    - "train" bleibt sonst "train".
    - "none" erhaelt location_default (Mehrheits-Split der offiziell
      gelabelten Clips dieses Ortes, siehe build_idmt_manifest.py), damit
      BG-Clips im selben Split landen wie die Events ihres Ortes.
      Ist location_default None, liefert die Funktion None (-> verwerfen).
 
    ACHTUNG: Sessions sind NICHT durchgehend split-rein -- z.B. hat
    Hohenwarte/2020-08-29 sowohl "test" als auch "train" in derselben
    Session. Deshalb wird nicht nach Session gehasht, sondern die
    offizielle Zuordnung pro Zeile uebernommen.
    """
    if official_split == "test":
        return "test"
    if location in IDMT_VAL_LOCATIONS:
        return "val"
    if official_split == "train":
        return "train"
    return location_default
 
 
def load_idmt_entries(manifest_csv):
    """
    Liest idmt_manifest.csv (Spalten: path, split, kind, exclude) und liefert
    dict split -> Liste von Eintraegen. Der Split kommt AUS DEM MANIFEST
    (offizieller IDMT-Split + sitzungsweise Val-Abzweigung), nicht aus
    assign_split(), weil ein Datei-Hash Ereignisse/Sitzungen/Mikrofon-
    Duplikate ueber Train/Test verteilen wuerde. Sprach-Clips (exclude)
    werden hier nochmals hart verworfen.
    """
    pool = {"train": [], "val": [], "test": []}
    with open(manifest_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if str(row.get("exclude", "False")).lower() in ("true", "1"):
                continue
            pool[row["split"]].append({
                "file": row["path"],
                "corpus": "idmt",
                "category": "road_vehicle" if row["kind"] == "vehicle_event" else "road_bg",
                "scad_clean_label": None,
                "clip_type": "event",      # kurzer Clip, wird NICHT gelooped
            })
    return pool


def load_demand_entries(manifest_csv):
    """
    Liest demand_segments.csv (Spalten: file, category, channel, seg_idx,
    start_s, split [, exclude]) -- erzeugt beim Zerteilen der DEMAND-
    Aufnahmen in 10-s-Segmente. Die Segment-WAVs liegen im selben Ordner wie
    das Manifest.

    Der Split kommt AUS DEM MANIFEST (zusammenhaengende Zeitbloecke pro
    Kategorie), nicht aus assign_split(): ein Hash ueber den Dateinamen
    wuerde benachbarte Segmente derselben Aufnahme ueber Train/Val/Test
    verteilen.
    Zeilen mit exclude=True (VAD-Treffer) und Zeilen, deren Datei nicht
    mehr existiert (manuell geloescht), werden verworfen.
    """
    seg_dir = Path(manifest_csv).parent
    pool = {"train": [], "val": [], "test": []}
    n_missing = 0
    with open(manifest_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if str(row.get("exclude", "False")).lower() in ("true", "1"):
                continue
            path = seg_dir / row["file"]
            if not path.exists():
                n_missing += 1
                continue
            pool[row["split"]].append({
                "file": str(path),
                "corpus": "demand",
                "category": DEMAND_FOLDER_TO_CATEGORY.get(row["category"], "unknown"),
                "scad_clean_label": None,
                "clip_type": "bed",
            })
    if n_missing:
        print(f"[demand] {n_missing} Manifest-Zeilen ohne Datei uebersprungen")
    return pool


def build_background_pool(background_files_with_corpus, sonyc_category_map=None,
                           scad_clean_map=None, idmt_pool=None, demand_pool=None):
    """
    Rueckgabe: dict split -> Liste von
        {"file":, "corpus":, "category":, "scad_clean_label":, "clip_type":}
    idmt_pool / demand_pool: Ergebnisse von load_idmt_entries() bzw.
    load_demand_entries() (fester Split aus dem jeweiligen Manifest).
    """
    pool = {"train": [], "val": [], "test": []}
    for f, corpus in background_files_with_corpus:
        category = resolve_category(f, corpus, sonyc_category_map)
        scad_label = None
        if corpus == "sonyc" and scad_clean_map is not None:
            scad_label = scad_clean_map.get(Path(f).name)
        split = assign_split(f"bgfile_{Path(f).name}")
        pool[split].append({
            "file": f, "corpus": corpus, "category": category,
            "scad_clean_label": scad_label,
            "clip_type": "bed",
        })
    for extra in (idmt_pool, demand_pool):
        if extra is not None:
            for split in pool:
                pool[split].extend(extra[split])
    return pool


CATEGORY_DIST_RANGES = {
    # DEMAND-Ordner-basierte Kategorien (siehe DEMAND_FOLDER_TO_CATEGORY)
    "traffic": (5.0, 20.0),
    "nature": (1.0, 15.0),
    "public_outdoor": (2.0, 15.0),
    "machinery": (5.0, 20.0),
    "mixed": (2.0, 15.0),
    # AudioSet-Namen aus sonyc_selection.select_clean_sonyc_labels()
    # (ueber labelmap_sonyc_audioset.xlsx), falls der strengere
    # SONYC-Selektionsansatz statt load_sonyc_category_map() genutzt wird
    "Engine": (5.0, 20.0),
    "Jackhammer": (3.0, 15.0),
    "Chainsaw": (3.0, 15.0),
    "Vehicle horn, car horn, honking": (5.0, 20.0),
    "Siren": (10.0, 20.0),
    "Music": (1.0, 15.0),
    "Dog": (1.0, 10.0),
    # IDMT-Traffic (Strassenaufnahmen)
    "road_vehicle": (3.0, 20.0),
    "road_bg": (3.0, 20.0),
    # generischer Default
    "unknown": (1.0, 8.0),
}