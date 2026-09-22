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


def _load_sonyc_voice_flags(out_dir):
    """Lädt annotations.csv (klein) und liefert Set der Dateinamen OHNE
    erkannte Sprache (7_human-voice_presence == 0), aggregiert über alle
    Annotationen einer Datei (falls irgendein Annotator Stimme markiert
    hat, wird die Datei ausgeschlossen)."""
    ann_path = os.path.join(out_dir, "annotations.csv")
    if not os.path.exists(ann_path):
        print("Lade annotations.csv ...")
        r = requests.get(SONYC_ANNOTATIONS_URL)
        r.raise_for_status()
        os.makedirs(out_dir, exist_ok=True)
        with open(ann_path, "wb") as f:
            f.write(r.content)

    voice_flag = {}
    with open(ann_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fname = row["audio_filename"]
            has_voice = row.get("7_human-voice_presence", "0") == "1"
            voice_flag[fname] = voice_flag.get(fname, False) or has_voice

    return {f for f, has_voice in voice_flag.items() if not has_voice}


def sonyc_stream_shard(shard_idx, out_dir, n_remaining, allowed_files=None):
    """Streamt einen SONYC-Audio-Shard und bricht ab, sobald n_remaining
    passende Dateien extrahiert wurden -- lädt NICHT den ganzen Shard."""
    url = f"{SONYC_BASE}/audio-{shard_idx}.tar.gz?download=1"
    r = requests.get(url, stream=True)
    r.raise_for_status()

    extracted = 0
    with tarfile.open(fileobj=r.raw, mode="r|gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            fname = os.path.basename(member.name)
            if allowed_files is not None and fname not in allowed_files:
                continue

            fobj = tar.extractfile(member)
            if fobj is None:
                continue
            with open(os.path.join(out_dir, fname), "wb") as out_f:
                out_f.write(fobj.read())

            extracted += 1
            if extracted >= n_remaining:
                break  # Verbindung wird beim Verlassen des with-Blocks geschlossen

    r.close()
    return extracted


def sonyc_fetch(args):
    os.makedirs(args.out, exist_ok=True)
    allowed = _load_sonyc_voice_flags(args.out) if args.exclude_voice else None

    if args.full:
        # Kompletten Datensatz laden: alle Shards vollständig ziehen
        for shard in range(SONYC_N_SHARDS):
            print(f"Lade Shard {shard}/{SONYC_N_SHARDS - 1} ...")
            got = sonyc_stream_shard(shard, args.out, n_remaining=10**9,
                                       allowed_files=allowed)
            print(f"  -> {got} Dateien extrahiert")
    else:
        # Test: über Shards iterieren, bis n Dateien erreicht sind
        remaining = args.n
        for shard in range(SONYC_N_SHARDS):
            if remaining <= 0:
                break
            print(f"Streame Shard {shard}, benötige noch {remaining} Dateien ...")
            got = sonyc_stream_shard(shard, args.out, remaining, allowed)
            remaining -= got
        print(f"Fertig: {args.n - remaining} Dateien in {args.out}")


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