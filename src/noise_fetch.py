"""
Bezug von DEMAND- und SONYC-UST-Noise-Daten.

Test (klein, wenig Speicher):
    python noise_fetch.py demand --categories NPARK OOFFICE --out ./noise/demand
    python noise_fetch.py sonyc --n 20 --exclude-voice --out ./noise/sonyc

Finaler Datensatz (alles):
    python noise_fetch.py demand --categories ALL --out ./noise/demand
    python noise_fetch.py sonyc --full --exclude-voice --out ./noise/sonyc

Benötigt: pip install requests
"""

import argparse
import csv
import io
import os
import tarfile
import zipfile
import time 

import requests

DEMAND_BASE = "https://zenodo.org/records/1227121/files"
DEMAND_CATEGORIES = [
    "DKITCHEN", "DLIVING", "DWASHING", "NFIELD", "NPARK", "NRIVER",
    "OHALLWAY", "OMEETING", "OOFFICE", "PCAFETER", "PRESTO", "PSTATION",
    "SPSQUARE", "STRAFFIC", "TBUS", "TCAR", "TMETRO",
]  # SCAFE existiert nur als 48k, daher hier ausgelassen

SONYC_BASE = "https://zenodo.org/records/3966543/files"
SONYC_N_SHARDS = 19  # audio-0.tar.gz ... audio-18.tar.gz
SONYC_ANNOTATIONS_URL = f"{SONYC_BASE}/annotations.csv?download=1"


def demand_download(categories, out_dir, sr="16k"):
    os.makedirs(out_dir, exist_ok=True)
    if categories == ["ALL"]:
        categories = DEMAND_CATEGORIES

    for cat in categories:
        zip_name = f"{cat}_{sr}.zip"
        url = f"{DEMAND_BASE}/{zip_name}?download=1"
        zip_path = os.path.join(out_dir, zip_name)

        print(f"Lade {zip_name} ...")
        r = requests.get(url, stream=True)
        r.raise_for_status()
        with open(zip_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)

        extract_dir = os.path.join(out_dir, cat)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(extract_dir)
        os.remove(zip_path)  # Zip nach Extraktion löschen, spart Speicher
        print(f"  -> extrahiert nach {extract_dir}")


VOICE_COL = "7_human-voice_presence"


def _load_sonyc_meta(out_dir):
    """Liefert (erlaubte Dateien ohne Stimme, Metadaten pro Datei)."""
    ann_path = os.path.join(out_dir, "annotations.csv")
    if not os.path.exists(ann_path):
        print("Lade annotations.csv ...")
        r = requests.get(SONYC_ANNOTATIONS_URL, timeout=(10, 120))
        r.raise_for_status()
        os.makedirs(out_dir, exist_ok=True)
        with open(ann_path, "wb") as f:
            f.write(r.content)

    has_voice, meta = {}, {}
    with open(ann_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert VOICE_COL in reader.fieldnames, \
            f"Spalte {VOICE_COL} fehlt. Vorhanden: {reader.fieldnames}"
        for row in reader:
            fn = row["audio_filename"]
            meta[fn] = (row["split"], row["sensor_id"])
            has_voice.setdefault(fn, False)
            if row[VOICE_COL] == "1":          # -1 (nicht annotiert) wird ignoriert
                has_voice[fn] = True

    allowed = {fn for fn, v in has_voice.items() if not v}
    print(f"{len(allowed)} von {len(has_voice)} Dateien ohne Stimmen-Annotation")
    return allowed, meta


def sonyc_stream_shard(shard_idx, out_dir, n_remaining, allowed_files=None,
                       retries=5):
    url = f"{SONYC_BASE}/audio-{shard_idx}.tar.gz?download=1"
    for attempt in range(1, retries + 1):
        try:
            extracted, kept = 0, []
            with requests.get(url, stream=True, timeout=(10, 60)) as r:
                r.raise_for_status()
                with tarfile.open(fileobj=r.raw, mode="r|gz") as tar:
                    for member in tar:
                        if not member.isfile():
                            continue
                        fname = os.path.basename(member.name)
                        if not fname.endswith(".wav"):
                            continue
                        if allowed_files is not None and fname not in allowed_files:
                            continue
                        target = os.path.join(out_dir, fname)
                        fobj = tar.extractfile(member)
                        if fobj is None:
                            continue
                        if not os.path.exists(target):      # Resume: Vorhandenes überspringen
                            with open(target, "wb") as out_f:
                                out_f.write(fobj.read())
                        kept.append(fname)
                        extracted += 1
                        if extracted >= n_remaining:
                            break
            return kept
        except (requests.RequestException, tarfile.TarError, EOFError, OSError) as e:
            print(f"  Shard {shard_idx}, Versuch {attempt}/{retries} fehlgeschlagen: {e}")
            time.sleep(10 * attempt)
    raise RuntimeError(f"Shard {shard_idx} nach {retries} Versuchen nicht ladbar")


def sonyc_fetch(args):
    os.makedirs(args.out, exist_ok=True)
    allowed, meta = _load_sonyc_meta(args.out) if args.exclude_voice else (None, None)
    if meta is None:
        _, meta = _load_sonyc_meta(args.out)
    manifest_path = os.path.join(args.out, "manifest.csv")

    remaining = 10**9 if args.full else args.n
    all_kept = []
    for shard in range(SONYC_N_SHARDS):
        if remaining <= 0:
            break
        marker = os.path.join(args.out, f".shard_{shard}.done")
        if args.full and os.path.exists(marker):
            print(f"Shard {shard} bereits fertig, überspringe.")
            continue
        print(f"Shard {shard}/{SONYC_N_SHARDS - 1} ...")
        kept = sonyc_stream_shard(shard, args.out, remaining, allowed)
        all_kept += kept
        remaining -= len(kept)
        print(f"  -> {len(kept)} Dateien")
        if args.full:
            open(marker, "w").close()

    # Manifest: welche Datei gehört zu welchem Split/Sensor
    new = not os.path.exists(manifest_path)
    with open(manifest_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["audio_filename", "split", "sensor_id"])
        for fn in all_kept:
            w.writerow([fn, *meta[fn]])


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    p_demand = sub.add_parser("demand")
    p_demand.add_argument("--categories", nargs="+", default=["NPARK"],
                           help="z.B. NPARK OOFFICE, oder ALL für alle 17")
    p_demand.add_argument("--sr", default="16k", choices=["16k", "48k"])
    p_demand.add_argument("--out", default="./demand")

    p_sonyc = sub.add_parser("sonyc")
    p_sonyc.add_argument("--n", type=int, default=20,
                          help="Anzahl Dateien für den Testfall")
    p_sonyc.add_argument("--full", action="store_true",
                          help="Kompletten Datensatz laden statt nur --n Dateien")
    p_sonyc.add_argument("--exclude-voice", action="store_true",
                          help="Aufnahmen mit erkannter Sprache ausschließen")
    p_sonyc.add_argument("--out", default="./sonyc")

    args = p.parse_args()
    if args.cmd == "demand":
        demand_download(args.categories, args.out, args.sr)
    elif args.cmd == "sonyc":
        sonyc_fetch(args)


if __name__ == "__main__":
    main()