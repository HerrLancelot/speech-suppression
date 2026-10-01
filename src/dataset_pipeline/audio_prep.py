import numpy as np
import json

def rms(x, eps=1e-10):
    return np.sqrt(np.mean(x**2) + eps)

def snr_scale_factor(speech_ref, background_ref, target_snr_db):
    speech_rms = rms(speech_ref)
    background_rms = rms(background_ref)
    desired_background_rms = speech_rms / (10 ** (target_snr_db / 20))
    return desired_background_rms / background_rms

def prepare_speech(signal, target_len):
    if len(signal) >= target_len:
        return signal[:target_len]
    return np.pad(signal, (0, target_len - len(signal)))  # Stille am Ende, kein Loop

def prepare_background(signal, target_len, rng, fade_len=200):
    if len(signal) >= target_len:
        start = rng.integers(0, len(signal) - target_len + 1)
        return signal[start:start + target_len]
    # Loopen mit kurzem Crossfade, um Klick am Nahtpunkt zu vermeiden
    reps = int(np.ceil(target_len / len(signal)))
    looped = np.tile(signal, reps)
    return looped[:target_len]

def save_metadata(path, sample_id, split, room_dim, floor_absorption,
                   sources, target_snr_db, achieved_snr_db, fs, target_len,
                   corpus_batch, clipped, output_paths):
    entry = {
        "sample_id": sample_id,
        "split": split,
        "corpus_batch": corpus_batch,        # z.B. "v1_librispeech_sonyc"
        "room_dim": room_dim,
        "floor_absorption": floor_absorption,
        "fs": fs,
        "target_len": target_len,
        "target_snr_db": target_snr_db,
        "achieved_snr_db": achieved_snr_db,
        "clipped": clipped,                  # True/False, aus deinem Clipping-Test
        "sources": [
            {
                "role": s["role"],
                "file": s["file_path"],
                "speaker_id": s.get("speaker_id"),      # nur bei Sprache
                "corpus": s.get("corpus"),               # z.B. "SONYC", "DEMAND"
                "category": s.get("category"),           # z.B. "traffic"
                "position": s["pos"],
                "distance": s["distance"],
                "azimuth": s["azimuth"],
                "delay": s["delay"],
            }
            for s in sources
        ],
        "output_paths": output_paths,   # mixture/speech_target/background_target
    }
    with open(path, "a") as f:
        f.write(json.dumps(entry) + "\n")