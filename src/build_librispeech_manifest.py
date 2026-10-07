"""
Baut ein manifest.csv fuer eine offizielle LibriSpeech-Verzeichnisstruktur
(z.B. wie sie auf dem Cluster liegt: train-clean-100/<speaker>/<chapter>/*.flac
+ <speaker>-<chapter>.trans.txt im selben Ordner).

Nutzt soundfile.info() statt sf.read() -- liest nur den Dateikopf fuer die
Dauer, dekodiert NICHT das ganze Audio. Bei grossen Splits (train-clean-360
etc.) ist das der Unterschied zwischen Sekunden und Stunden Laufzeit.

Output-Format identisch zu librispeech_stream_sample.py's manifest.csv
(file, speaker_id, duration_s, text), damit build_speech_pool() &
Co. unveraendert weiterfunktionieren, egal ob die Daten gestreamt oder
schon lokal auf dem Cluster liegen.

Aufruf:
    python build_librispeech_manifest.py \
        --root /pfad/zu/LibriSpeech/train-clean-100 \
        --out ./manifest_train-clean-100.csv
"""

import argparse
import csv
from pathlib import Path

import soundfile as sf


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True,
                   help="Split-Wurzelverzeichnis, z.B. .../LibriSpeech/train-clean-100")
    p.add_argument("--out", required=True, help="Pfad fuer manifest.csv")
    return p.parse_args()


def load_transcripts(trans_path):
    """Liest eine *.trans.txt Datei: Zeilen der Form
    '<speaker>-<chapter>-<uttid> TRANSKRIPT TEXT'."""
    texts = {}
    with open(trans_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            utt_id, _, text = line.partition(" ")
            texts[utt_id] = text
    return texts


def main():
    args = parse_args()
    root = Path(args.root)
    flac_files = sorted(root.rglob("*.flac"))
    print(f"{len(flac_files)} .flac-Dateien unter {root} gefunden.")

    # Cache fuer Transkript-Dateien, damit jede .trans.txt nur einmal
    # gelesen wird statt pro Utterance erneut (ein .trans.txt deckt
    # i.d.R. ~hundert Utterances desselben Kapitels ab).
    trans_cache = {}
    n_missing_trans = 0

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "speaker_id", "duration_s", "text"])

        for i, flac_path in enumerate(flac_files):
            stem = flac_path.stem  # z.B. "19-198-0001"
            speaker_id, chapter_id, _ = stem.split("-", 2)

            trans_path = flac_path.parent / f"{speaker_id}-{chapter_id}.trans.txt"
            if trans_path not in trans_cache:
                if trans_path.exists():
                    trans_cache[trans_path] = load_transcripts(trans_path)
                else:
                    trans_cache[trans_path] = {}

            text = trans_cache[trans_path].get(stem, "")
            if not text:
                n_missing_trans += 1

            info = sf.info(str(flac_path))  # nur Header, kein Decode
            duration_s = info.frames / info.samplerate

            writer.writerow([str(flac_path), speaker_id, round(duration_s, 3), text])

            if (i + 1) % 20000 == 0:
                print(f"  {i + 1}/{len(flac_files)} verarbeitet ...")

    print(f"Fertig: {args.out}")
    if n_missing_trans:
        print(f"Warnung: {n_missing_trans} Dateien ohne gefundenes Transkript.")


if __name__ == "__main__":
    main()