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
from scipy.signal import fftconvolve


def rms(x, eps=1e-10):
    return np.sqrt(np.mean(x**2) + eps)


def active_rms(x, fs, frame_ms=20, gate_db=-40.0, eps=1e-10):
    """RMS nur ueber 'aktive' Frames: Frames, deren Leistung weniger als
    |gate_db| dB unter dem lautesten Frame liegt. Stille/Pausen (Padding,
    Luecken zwischen Gespraechs-Turns, leere Teile um einen kurzen Event-Clip)
    zaehlen nicht mit. Dauerhafte Geraeusche (Beds) sind komplett 'aktiv',
    dort entspricht das dem normalen RMS."""
    x = np.asarray(x, dtype=np.float64)
    n = max(int(fs * frame_ms / 1000), 1)
    k = len(x) // n
    if k == 0:
        return rms(x)
    power = (x[:k * n].reshape(k, n) ** 2).mean(axis=1)
    peak = power.max()
    if peak <= 0:
        return rms(x)
    gate = power > peak * 10 ** (gate_db / 10)
    return np.sqrt(power[gate].mean() + eps)


def snr_scale_factor(speech_ref, background_ref, target_snr_db, fs=None):
    """fs gesetzt -> SNR ueber die AKTIVEN Anteile beider Signale (active_rms);
    fs=None -> altes Verhalten (RMS ueber den ganzen Frame inkl. Stille)."""
    if fs is None:
        speech_rms = rms(speech_ref)
        background_rms = rms(background_ref)
    else:
        speech_rms = active_rms(speech_ref, fs)
        background_rms = active_rms(background_ref, fs)
    desired_background_rms = speech_rms / (10 ** (target_snr_db / 20))
    return desired_background_rms / background_rms


def prepare_speech(signal, target_len):
    if len(signal) >= target_len:
        return signal[:target_len]
    return np.pad(signal, (0, target_len - len(signal)))  # Stille am Ende, kein Loop


def prepare_background(signal, target_len, rng, fade_len=200, ref_rms=None):
    """Dauerhintergrund ("bed"): zufaelliger Ausschnitt bzw. Loop auf Ziel-Laenge.
    ref_rms: optionaler Ziel-RMS (None = Rohpegel der Datei behalten)."""
    if len(signal) >= target_len:
        start = rng.integers(0, len(signal) - target_len + 1)
        out = signal[start:start + target_len]
    else:
        # Loopen, um die Ziel-Länge zu erreichen
        reps = int(np.ceil(target_len / len(signal)))
        out = np.tile(signal, reps)[:target_len]
    if ref_rms is not None:
        out = out * (ref_rms / rms(out))   # neues Array, Cache bleibt unveraendert
    return out.astype(np.float32)


def prepare_event(signal, target_len, rng, fade_len=480, ref_rms=None):
    """Kurzer Clip ("event", z.B. IDMT-Vorbeifahrt): KEIN Loop. Der Clip wird
    mit Fade-in/-out an einer zufaelligen Position in einen stillen Frame der
    Laenge target_len gesetzt. ref_rms bezieht sich auf den Clip selbst
    (aktiver Teil), nicht auf den Frame mit Nullen.
    Rueckgabe: (frame, onset_in_samples)"""
    sig = np.array(signal[:target_len], dtype=np.float32)   # Kopie, Cache bleibt unveraendert
    if ref_rms is not None:
        sig = (sig * (ref_rms / rms(sig))).astype(np.float32)
    n = len(sig)
    fl = min(fade_len, n // 2)
    if fl > 0:
        ramp = np.linspace(0.0, 1.0, fl, dtype=np.float32)
        sig[:fl] *= ramp
        sig[-fl:] *= ramp[::-1]
    onset = int(rng.integers(0, target_len - n + 1))
    frame = np.zeros(target_len, dtype=np.float32)
    frame[onset:onset + n] = sig
    return frame, onset


def make_loopable(x, xfade=1600):
    """Kuerzt x um xfade Samples und blendet das Ende (equal-power) in den
    Anfang ein. Das Ergebnis ist periodisch ohne Sprung an der Naht -> kann
    zirkulaer verschoben/getiled werden, ohne Klick."""
    x = np.asarray(x, dtype=np.float32)
    n = len(x)
    f = min(int(xfade), n // 4)
    if f < 2:
        return x.copy()
    t = np.linspace(0.0, np.pi / 2, f, dtype=np.float32)
    y = x[:n - f].copy()
    y[:f] = x[:f] * np.sin(t) + x[n - f:] * np.cos(t)
    return y


def decorrelated_copies(signal, k, target_len, rng, xfade=1600, allpass_taps=512):
    """k gegenseitig dekorrelierte Kopien EINES Hintergrundsignals (Basis fuer
    ein diffuses Feld). Identische Signale auf mehreren Positionen waeren
    kohaerent (-> Kammfilter / eine Quelle mit anderer Richtung), kein diffuses
    Feld. Dekorrelation durch (1) gleichmaessig verteilte zirkulaere
    Zeitversaetze und (2) einen zufaelligen Allpass (Betrag 1, Zufallsphase)
    je Kopie -- (2) bricht die Kohaerenz auch bei tonalen/periodischen
    Geraeuschen. Gesamtleistung der k Kopien = Leistung des Originals
    (je Kopie 1/sqrt(k)), damit das Feld nicht lauter wird als ein Punktbed.
    Rueckgabe: Array (k, target_len), float32."""
    loop = make_loopable(signal, xfade)
    period = len(loop)
    spacing = period / k
    shifts = (np.arange(k) * spacing + rng.uniform(0, 0.5 * spacing, size=k)
              + rng.integers(0, period)).astype(np.int64) % period
    out = np.empty((k, target_len), dtype=np.float32)
    for i, s in enumerate(shifts):
        y = loop[(np.arange(target_len) + s) % period]
        ph = rng.uniform(-np.pi, np.pi, allpass_taps // 2 + 1)
        ph[0] = 0.0
        ph[-1] = 0.0                                  # DC / Nyquist reell
        h = np.fft.irfft(np.exp(1j * ph), n=allpass_taps)
        out[i] = fftconvolve(y, h, mode="full")[:target_len] / np.sqrt(k)
    return out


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