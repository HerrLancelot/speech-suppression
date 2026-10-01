"""
audio_prep.py

Grundfunktionen für Signalvorbereitung, SNR-Skalierung und das Speichern
der fertigen Samples. Aufbauend auf der bisherigen Version -- neu sind
save_sample() (Float32-WAV statt int16, siehe Diskussion zu Clipping)
und peak_diagnostics() (Diagnose statt Rescale, da Float32 keinen
harten Wertebereich hat).
"""

import numpy as np
from pathlib import Path
from scipy.io import wavfile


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
    # Loopen, um die Ziel-Länge zu erreichen
    reps = int(np.ceil(target_len / len(signal)))
    looped = np.tile(signal, reps)
    return looped[:target_len]


def peak_diagnostics(mixture, speech_target, background_target):
    peaks = {
        "mixture": float(np.max(np.abs(mixture))),
        "speech_target": float(np.max(np.abs(speech_target))),
        "background_target": float(np.max(np.abs(background_target))),
    }
    exceeds_unit_range = any(p > 1.0 for p in peaks.values())
    return peaks, exceeds_unit_range


def save_sample(sample_id, mixture, speech_target, background_target, out_dir, fs):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mix_path = out_dir / f"{sample_id}_mixture.wav"
    speech_path = out_dir / f"{sample_id}_speech.wav"
    bg_path = out_dir / f"{sample_id}_background.wav"

    # scipy.io.wavfile erwartet bei Mehrkanal-Audio Shape (n_samples, n_channels)
    wavfile.write(str(mix_path), fs, mixture.T.astype(np.float32))
    wavfile.write(str(speech_path), fs, speech_target.astype(np.float32))
    wavfile.write(str(bg_path), fs, background_target.astype(np.float32))

    return {
        "mixture": str(mix_path),
        "speech_target": str(speech_path),
        "background_target": str(bg_path),
    }
