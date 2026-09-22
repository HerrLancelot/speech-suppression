"""
Grundgerüst: Zieht N Utterances per Streaming aus LibriSpeech (kein voller
Download), speichert sie lokal als .wav und schreibt ein Manifest (CSV).

Für Tests:   python librispeech_stream_sample.py --split dev-clean --n 20
Später für den großen Datensatz: einfach --n und ggf. --split hochsetzen,
der Rest des Codes bleibt identisch (siehe Hinweis unten).

Benötigt:
    pip install datasets soundfile numpy
"""

import argparse
import csv
import os
import random

import io

import numpy as np
import soundfile as sf
from datasets import load_dataset
from datasets import Audio


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--split",
        default="dev-clean",
        choices=["dev-clean", "dev-other", "test-clean", "test-other",
                 "train-clean-100", "train-clean-360", "train-other-500"],
        help="LibriSpeech-Split. Für Tests: dev-clean/test-clean. "
             "Für den großen Datensatz: train-clean-100 o.ä.",
    )
    p.add_argument("--n", type=int, default=20,
                    help="Anzahl zu ziehender Utterances")
    p.add_argument("--seed", type=int, default=42,
                    help="Fester Seed für reproduzierbare Auswahl")
    p.add_argument("--out_dir", default="./ls_sample",
                    help="Zielordner für Audio + Manifest")
    p.add_argument("--min_dur", type=float, default=0.0,
                    help="Minimale Utterance-Dauer in Sekunden (Filter)")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    audio_dir = os.path.join(args.out_dir, "audio")
    os.makedirs(audio_dir, exist_ok=True)

    random.seed(args.seed)

    # Streaming: es wird NICHTS lokal vorgehalten außer dem, was wir
    # tatsächlich rausziehen und selbst speichern.
    ds = load_dataset(
        "openslr/librispeech_asr", "clean", split=_map_split(args.split), streaming=True
    )
    # decode=False: liefert rohe Bytes statt das Array über torchcodec zu
    # dekodieren. Dekodierung übernehmen wir unten selbst mit soundfile
    # (umgeht das kaputte torchcodec-DLL-Loading unter Windows).
    ds = ds.cast_column("audio", Audio(decode=False))

    # Reservoir Sampling, damit wir bei Streaming-Daten ohne bekannte
    # Gesamtlänge trotzdem eine echte Zufallsauswahl über den ganzen
    # Split bekommen (nicht nur die ersten N Einträge).
    reservoir = []
    for i, example in enumerate(ds):
        audio, sr = sf.read(io.BytesIO(example["audio"]["bytes"]), dtype="float32")
        dur = len(audio) / sr
        if dur < args.min_dur:
            continue
        if len(reservoir) < args.n:
            reservoir.append(example)
        else:
            j = random.randint(0, i)
            if j < args.n:
                reservoir[j] = example

    manifest_path = os.path.join(args.out_dir, "manifest.csv")
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "speaker_id", "duration_s", "text"])

        for idx, ex in enumerate(reservoir):
            audio, sr = sf.read(io.BytesIO(ex["audio"]["bytes"]), dtype="float32")
            fname = f"{ex['speaker_id']}_{ex['chapter_id']}_{idx:04d}.wav"
            fpath = os.path.join(audio_dir, fname)
            sf.write(fpath, audio, sr)

            writer.writerow([
                fpath,
                ex["speaker_id"],
                round(len(audio) / sr, 3),
                ex["text"],
            ])

    print(f"{len(reservoir)} Utterances gespeichert unter: {audio_dir}")
    print(f"Manifest: {manifest_path}")


def _map_split(split):
    # huggingface librispeech_asr("clean") kennt train.100/train.360/
    # validation/test; "clean"-Konfig deckt dev-clean/test-clean/
    # train-clean-* ab, "other" separat falls gebraucht.
    mapping = {
        "dev-clean": "validation",
        "test-clean": "test",
        "train-clean-100": "train.100",
        "train-clean-360": "train.360",
    }
    if split not in mapping:
        raise ValueError(
            f"'{split}' liegt in der 'other'-Konfiguration – lade dafür "
            f"load_dataset('openslr/librispeech_asr', 'other', streaming=True) statt 'clean'."
        )
    return mapping[split]


if __name__ == "__main__":
    main()