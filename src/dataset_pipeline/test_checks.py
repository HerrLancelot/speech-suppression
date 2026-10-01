"""
test_checks.py

Ergänzende Checks zur Pipeline (audio_prep.py + initialize_room.py), bevor es
in die Massengenerierung geht. Jeder Test ist eine eigene Funktion und kann
einzeln aufgerufen werden.

    python test_checks.py
"""

import time
import numpy as np
import librosa
import pyroomacoustics as pra

import audio_prep
import initialize_room as ir
from pathlib import Path

# ---------------------------------------------------------------------------
# KONFIGURATION -- an deine echten Dateien anpassen (gleiche Werte wie in
# test_pipeline.py, damit die Ergebnisse vergleichbar sind)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]

SPEECH_FILE = str(PROJECT_ROOT) + "/ls_sample/audio/1673_143397_0001.wav"
BACKGROUND_FILES = [
    str(PROJECT_ROOT) + "/noise/demand/NPARK/NPARK/ch16.wav",
    str(PROJECT_ROOT) + "/noise/sonyc/37_007954.wav",
    str(PROJECT_ROOT) + "/noise/sonyc/01_001971.wav",
    str(PROJECT_ROOT) + "/noise/sonyc/01_009487.wav",
    str(PROJECT_ROOT) + "/noise/sonyc/05_008055.wav",
    str(PROJECT_ROOT) + "/noise/sonyc/09_002715.wav",
    str(PROJECT_ROOT) + "/noise/sonyc/13_011005.wav",
    str(PROJECT_ROOT) + "/noise/sonyc/19_006131.wav",
]

TARGET_SR = 16000
TARGET_LEN_SEC = 10.0
TARGET_LEN = int(TARGET_LEN_SEC * TARGET_SR)
TARGET_SNR_DB = 5.0
SEED = 42

ROOM_DIM = [20, 20, 4]
SPEECH_DIST_RANGE = (1.0, 3.0)
BG_DIST_RANGE = (1.0, 8.0)
N_BG_SOURCES_RANGE = (1, min(3, len(BACKGROUND_FILES)) + 1)


def load_mono(path, target_sr):
    sig, _ = librosa.load(path, sr=target_sr, mono=True)
    return sig.astype(np.float32)


def load_prepared_signals(seed=SEED):
    """Lädt Speech + Backgrounds und bringt sie auf TARGET_LEN (wie in test_pipeline.py)."""
    rng = np.random.default_rng(seed)
    speech = load_mono(SPEECH_FILE, TARGET_SR)
    backgrounds = [load_mono(p, TARGET_SR) for p in BACKGROUND_FILES]
    speech = audio_prep.prepare_speech(speech, TARGET_LEN)
    backgrounds = [audio_prep.prepare_background(b, TARGET_LEN, rng) for b in backgrounds]
    return speech, backgrounds


def build_room(speech, backgrounds, seed):
    """Baut eine frische Szene + Raum -- jeder Check braucht seinen eigenen room,
    da room.simulate() den internen State des Room-Objekts verändert."""
    rng = np.random.default_rng(seed)
    sources, mic_locs = ir.generate_scene(
        speech_signal=speech,
        background_signals=backgrounds,
        speech_dist_range=SPEECH_DIST_RANGE,
        bg_dist_range=BG_DIST_RANGE,
        n_bg_sources_range=N_BG_SOURCES_RANGE,
        mic_height=1.2,
        source_height=1.6,
        rng=rng,
    )
    floor_material = pra.Material("rough_concrete")
    room = ir.initialize_room(
        room_dim=ROOM_DIM,
        fs=TARGET_SR,
        sound_sources=[(s["pos"], s["signal"], s["delay"]) for s in sources],
        mic_locations=mic_locs,
        floor_material=floor_material,
    )
    return room, sources


# ---------------------------------------------------------------------------
# TEST A: SNR an ALLEN Mikrofonen, nicht nur am Referenzkanal
# ---------------------------------------------------------------------------
def compute_multi_channel_snr(room, sound_sources, target_snr_db, target_len=None):
    """Wie ir.simulate(), gibt aber das SNR pro Mikrofonkanal zurück statt nur
    Mixture/Target am ref_mic."""
    premix = room.simulate(return_premix=True)
    speech_idx = [i for i, s in enumerate(sound_sources) if s["role"] == "speech"]
    background_idx = [i for i, s in enumerate(sound_sources) if s["role"] == "background"]

    speech_multi = premix[speech_idx].sum(axis=0)
    background_multi = premix[background_idx].sum(axis=0)

    scale = audio_prep.snr_scale_factor(speech_multi[0], background_multi[0], target_snr_db)
    background_multi = background_multi * scale

    if target_len is not None:
        speech_multi = speech_multi[:, :target_len]
        background_multi = background_multi[:, :target_len]

    n_mics = speech_multi.shape[0]
    snrs = np.array([
        20 * np.log10(audio_prep.rms(speech_multi[ch]) / audio_prep.rms(background_multi[ch]))
        for ch in range(n_mics)
    ])
    return snrs


def test_snr_all_mics(speech, backgrounds, target_snr_db=TARGET_SNR_DB, seed=SEED):
    print("\n--- Test A: SNR pro Mikrofon ---")
    room, sources = build_room(speech, backgrounds, seed)
    snrs = compute_multi_channel_snr(room, sources, target_snr_db, target_len=TARGET_LEN)
    print("SNR pro Mikrofon [dB]:", np.round(snrs, 2))
    print(f"Ziel: {target_snr_db} dB | max. Abweichung: {np.max(np.abs(snrs - target_snr_db)):.2f} dB")
    return snrs


# ---------------------------------------------------------------------------
# TEST B: Clipping-Rate über viele Szenen
# ---------------------------------------------------------------------------
def test_clipping_rate(speech, backgrounds, n_scenes=50, target_snr_db=TARGET_SNR_DB):
    print(f"\n--- Test B: Clipping-Rate über {n_scenes} Szenen ---")
    clipped = 0
    peaks = []
    for i in range(n_scenes):
        room, sources = build_room(speech, backgrounds, seed=1000 + i)
        mixture, _, _ = ir.simulate(
            room, sources, target_snr_db=target_snr_db, ref_mic_idx=0, target_len=TARGET_LEN
        )
        peak = np.max(np.abs(mixture))
        peaks.append(peak)
        if peak > 1.0:
            clipped += 1
    rate = clipped / n_scenes
    print(f"Clipping-Rate: {rate * 100:.1f}% ({clipped}/{n_scenes})")
    print(f"Peak-Werte: min={min(peaks):.3f}, max={max(peaks):.3f}, mean={np.mean(peaks):.3f}")
    return rate


# ---------------------------------------------------------------------------
# TEST C: Längen-Extremfälle (kurz -> Loop, lang -> Crop)
# ---------------------------------------------------------------------------
def test_length_edge_cases():
    print("\n--- Test C: Längen-Extremfälle ---")
    rng = np.random.default_rng(SEED)

    short_bg = rng.standard_normal(int(0.3 * TARGET_LEN)).astype(np.float32)  # -> Loop-Pfad
    long_bg = rng.standard_normal(int(2.5 * TARGET_LEN)).astype(np.float32)   # -> Crop-Pfad

    out_short = audio_prep.prepare_background(short_bg, TARGET_LEN, rng)
    out_long = audio_prep.prepare_background(long_bg, TARGET_LEN, rng)
    assert len(out_short) == TARGET_LEN, "Loop-Pfad liefert falsche Länge"
    assert len(out_long) == TARGET_LEN, "Crop-Pfad liefert falsche Länge"
    print(f"Loop-Pfad (kurze Datei, {len(short_bg)} -> {len(out_short)} Samples): OK")
    print(f"Crop-Pfad (lange Datei, {len(long_bg)} -> {len(out_long)} Samples): OK")

    short_speech = rng.standard_normal(int(0.3 * TARGET_LEN)).astype(np.float32)
    out_speech_short = audio_prep.prepare_speech(short_speech, TARGET_LEN)
    assert len(out_speech_short) == TARGET_LEN
    assert np.all(out_speech_short[len(short_speech):] == 0), "Padding sollte Stille sein"
    print(f"Pad-Pfad (kurze Sprache, {len(short_speech)} -> {len(out_speech_short)} Samples): "
          f"Länge OK, Padding ist Stille")


# ---------------------------------------------------------------------------
# TEST D: Extremwerte des SNR-Bereichs
# ---------------------------------------------------------------------------
def test_extreme_snr(speech, backgrounds, snr_values=(-5, 20)):
    print("\n--- Test D: Extremwerte SNR-Bereich ---")
    for snr_db in snr_values:
        room, sources = build_room(speech, backgrounds, seed=SEED)
        _, speech_t, bg_t = ir.simulate(
            room, sources, target_snr_db=snr_db, ref_mic_idx=0, target_len=TARGET_LEN
        )
        achieved = 20 * np.log10(audio_prep.rms(speech_t) / audio_prep.rms(bg_t))
        bg_peak = np.max(np.abs(bg_t))
        bg_int16_peak = int(bg_peak * 32767)
        print(f"Ziel-SNR {snr_db:+d} dB -> erreicht {achieved:.2f} dB | "
              f"Background-Peak {bg_peak:.6f} (~{bg_int16_peak} von 32767 int16-Stufen)")
        if bg_int16_peak < 10:
            print("  WARNUNG: Background verschwindet bei int16-Quantisierung praktisch.")


# ---------------------------------------------------------------------------
# TEST E: Laufzeit pro Sample
# ---------------------------------------------------------------------------
def test_runtime(speech, backgrounds, n_scenes=20):
    print(f"\n--- Test E: Laufzeit über {n_scenes} Szenen ---")
    t0 = time.perf_counter()
    for i in range(n_scenes):
        room, sources = build_room(speech, backgrounds, seed=2000 + i)
        ir.simulate(room, sources, target_snr_db=TARGET_SNR_DB, ref_mic_idx=0, target_len=TARGET_LEN)
    dt = time.perf_counter() - t0
    per_sample = dt / n_scenes
    print(f"{n_scenes} Szenen in {dt:.1f}s -> {per_sample * 1000:.0f} ms/Sample")
    print(f"Hochgerechnet auf 10.000 Samples: {per_sample * 10000 / 60:.1f} Minuten")


if __name__ == "__main__":
    speech, backgrounds = load_prepared_signals()

    test_snr_all_mics(speech, backgrounds)
    test_clipping_rate(speech, backgrounds, n_scenes=50)
    test_length_edge_cases()
    test_extreme_snr(speech, backgrounds)
    test_runtime(speech, backgrounds, n_scenes=20)
