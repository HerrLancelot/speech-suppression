"""
test_pipeline.py

Testet die bestehende Pipeline (audio_prep.py + initialize_room.py) end-to-end
an echten Testaudios: Laden -> Länge fixieren -> Szene/Raum aufbauen ->
simulieren -> SNR kontrollieren -> Ergebnisse als WAV + Plot speichern.

Einfach SPEECH_FILE / BACKGROUND_FILES unten anpassen und ausführen:
    python test_pipeline.py
"""

import os
import numpy as np
import librosa
import matplotlib.pyplot as plt
import pyroomacoustics as pra
from scipy.io import wavfile

import audio_prep
import initialize_room as ir
from pathlib import Path

# ---------------------------------------------------------------------------
# 1) KONFIGURATION -- hier deine Pfade/Werte eintragen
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
TARGET_SNR_DB = 10.0
SEED = 42

ROOM_DIM = [20, 20, 4]          # groß genug für bg_dist_range unten wählen!
SPEECH_DIST_RANGE = (1.0, 3.0)
BG_DIST_RANGE = (1.0, 8.0)
N_BG_SOURCES_RANGE = (1, min(3, len(BACKGROUND_FILES)) + 1)  # obere Grenze exklusiv

OUT_DIR = "test_out"
os.makedirs(OUT_DIR, exist_ok=True)

rng = np.random.default_rng(SEED)


# ---------------------------------------------------------------------------
# 2) AUDIO LADEN + AUF ZIEL-SAMPLERATE BRINGEN
# ---------------------------------------------------------------------------
def load_mono(path, target_sr):
    sig, _ = librosa.load(path, sr=target_sr, mono=True)
    return sig.astype(np.float32)


speech = load_mono(SPEECH_FILE, TARGET_SR)
backgrounds = [load_mono(p, TARGET_SR) for p in BACKGROUND_FILES]

target_len = int(TARGET_LEN_SEC * TARGET_SR)

speech = audio_prep.prepare_speech(speech, target_len)
backgrounds = [audio_prep.prepare_background(b, target_len, rng) for b in backgrounds]

assert len(backgrounds) >= N_BG_SOURCES_RANGE[1] - 1, (
    "Weniger Background-Dateien als die maximale Anzahl gezogener Quellen "
    "(rng.choice mit replace=False schlägt sonst fehl)."
)

# ---------------------------------------------------------------------------
# 3) SZENE + RAUM AUFBAUEN
# ---------------------------------------------------------------------------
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

print(f"Quellen in der Szene: {len(sources)} "
      f"(1 speech + {len(sources) - 1} background)")

# ---------------------------------------------------------------------------
# 4) SIMULIEREN (Faltung + SNR-Rescale passiert in ir.simulate)
# ---------------------------------------------------------------------------
mixture, speech_target, background_target = ir.simulate(
    room, sources, target_snr_db=TARGET_SNR_DB, ref_mic_idx=0, target_len=target_len
)

# ---------------------------------------------------------------------------
# 5) SNR-KONTROLLE -- prüft, ob das reskalierte Ergebnis wirklich stimmt
# ---------------------------------------------------------------------------
achieved_snr = 20 * np.log10(
    audio_prep.rms(speech_target) / audio_prep.rms(background_target)
)
print(f"Ziel-SNR:       {TARGET_SNR_DB:.2f} dB")
print(f"Erreichtes SNR: {achieved_snr:.2f} dB  (am Referenzkanal, nach Faltung)")
assert abs(achieved_snr - TARGET_SNR_DB) < 0.1, "SNR weicht zu stark vom Ziel ab!"

# ---------------------------------------------------------------------------
# 6) ERGEBNISSE SPEICHERN
# ---------------------------------------------------------------------------

wavfile.write(f"{OUT_DIR}/mixture_ch0.wav", TARGET_SR, mixture[0].astype(np.float32))
wavfile.write(f"{OUT_DIR}/speech_target.wav", TARGET_SR, speech_target.astype(np.float32))
wavfile.write(f"{OUT_DIR}/background_target.wav", TARGET_SR, background_target.astype(np.float32))

# ---------------------------------------------------------------------------
# 7) PLOT ZUR SICHTKONTROLLE
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(3, 1, figsize=(12, 6), sharex=True)
t = np.arange(len(speech_target)) / TARGET_SR
axes[0].plot(t, speech_target); axes[0].set_title("Speech (ref mic)")
axes[1].plot(t, background_target); axes[1].set_title("Background (ref mic, reskaliert)")
axes[2].plot(t, mixture[0]); axes[2].set_title("Mixture (ref mic)")
axes[2].set_xlabel("Zeit [s]")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/waveforms.png")

print(f"\nFertig. Ausgaben in: {OUT_DIR}/")
