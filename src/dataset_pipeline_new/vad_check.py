"""
vad_check.py -- paralleler VAD-Check fuer viele kurze Clips (z.B. IDMT, SONYC).

Aufruf (in tmux):
    python vad_check.py --audio-dir /pfad/IDMT_Traffic/audio --out idmt_vad.csv --workers 8

Ergebnis: CSV mit Spalten file, speech_frac (max. Sprachanteil ueber alle
Kanaele). Konservative Parameter: lieber zu viel markieren als zu wenig.
Benoetigt: pip install silero-vad soundfile scipy pandas
"""

import argparse
import multiprocessing as mp
import time
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import resample_poly

TARGET_SR = 16000
THRESHOLD = 0.3
MIN_SPEECH_MS = 100

_vad = None


def _init_worker():
    global _vad
    torch.set_num_threads(1)          # ein Thread pro Prozess, sonst Ueberbuchung
    from silero_vad import load_silero_vad
    _vad = load_silero_vad()


def _check(path):
    from silero_vad import get_speech_timestamps
    try:
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        fracs = []
        for c in range(x.shape[1]):
            ch = x[:, c]
            if sr != TARGET_SR:
                g = gcd(sr, TARGET_SR)
                ch = resample_poly(ch, TARGET_SR // g, sr // g).astype(np.float32)
            ts = get_speech_timestamps(
                torch.from_numpy(ch), _vad, sampling_rate=TARGET_SR,
                threshold=THRESHOLD, min_speech_duration_ms=MIN_SPEECH_MS,
            )
            fracs.append(sum(t["end"] - t["start"] for t in ts) / max(len(ch), 1))
        return Path(path).name, max(fracs), ""
    except Exception as e:                      # defekte Datei darf den Lauf nicht beenden
        return Path(path).name, float("nan"), repr(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4,
                    help="Anzahl ZUGEWIESENER Kerne (nicht die des ganzen Knotens)")
    ap.add_argument("--limit", type=int, default=None, help="nur die ersten N Dateien (Test)")
    args = ap.parse_args()

    files = sorted(str(p) for p in Path(args.audio_dir).glob("*.wav"))
    if args.limit:
        files = files[:args.limit]
    assert files, f"Keine WAVs in {args.audio_dir}"
    print(f"{len(files)} Dateien, {args.workers} Worker", flush=True)

    rows, t0 = [], time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, initializer=_init_worker) as pool:
        for i, r in enumerate(pool.imap(_check, files, chunksize=32), 1):
            rows.append(r)
            if i % 1000 == 0:
                print(f"{i}/{len(files)}  ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows, columns=["file", "speech_frac", "error"])
    df.to_csv(args.out, index=False)
    print(f"fertig: {(df.speech_frac > 0).sum()} mit Treffer, "
          f"{df.error.ne('').sum()} Fehler -> {args.out}", flush=True)


if __name__ == "__main__":
    main()