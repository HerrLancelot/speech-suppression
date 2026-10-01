import numpy as np
import matplotlib.pyplot as plt
import pyroomacoustics as pra
from scipy.io import wavfile
import librosa
from scipy.signal import fftconvolve
import audio_prep

def initialize_room(room_dim, fs, sound_sources, mic_locations, floor_material):

    materials = {
    'floor':   floor_material,  
    'ceiling': pra.Material(energy_absorption=1.0),  #quasi komplett absorbierend
    'east':    pra.Material(energy_absorption=1.0),
    'west':    pra.Material(energy_absorption=1.0),
    'north':   pra.Material(energy_absorption=1.0),
    'south':   pra.Material(energy_absorption=1.0),
    }

    room = pra.ShoeBox(
    room_dim,
    fs=fs,
    materials=materials,
    max_order=1,          # nur Direktpfad + einfache Reflexion über den Boden
    air_absorption=True,
    )

    room_center = np.array([room_dim[0] / 2, room_dim[1] / 2, 0])

    def to_room_coords(local_pos):
        return (np.array(local_pos) + room_center).tolist()

    mic_position = room_center
    mic_locs = mic_locations.copy()
    mic_locs[0] += mic_position[0]
    mic_locs[1] += mic_position[1]
    room.add_microphone_array(mic_locs)

    for pos, signal, delay in sound_sources:
        room.add_source(to_room_coords(pos), signal = signal, delay = delay)

    return room


def simulate(room, sound_sources, target_snr_db, ref_mic_idx=0, target_len=None):
    premix = room.simulate(return_premix=True)  # shape: (n_sources, n_mics, n_samples)

    speech_idx = [i for i, s in enumerate(sound_sources) if s["role"] == "speech"]
    background_idx = [i for i, s in enumerate(sound_sources) if s["role"] == "background"]

    speech_multi = premix[speech_idx].sum(axis=0)        # (n_mics, n_samples)
    background_multi = premix[background_idx].sum(axis=0)

    scale = audio_prep.snr_scale_factor(speech_multi[ref_mic_idx], background_multi[ref_mic_idx], target_snr_db)
    background_multi = background_multi * scale

    mixture = speech_multi + background_multi
    speech_target = speech_multi[ref_mic_idx]
    background_target = background_multi[ref_mic_idx]

    if target_len is not None:
        mixture = mixture[:, :target_len]
        speech_target = speech_target[:target_len]
        background_target = background_target[:target_len]

    return mixture, speech_target, background_target

def generate_scene(speech_signal, background_signals, 
                    speech_dist_range, bg_dist_range, 
                    n_bg_sources_range, mic_height, source_height, rng):
    sources = [{
        "pos": _polar_to_pos(
            r=rng.uniform(*speech_dist_range),
            theta=rng.uniform(0, 2*np.pi),
            height=source_height,
        ),
        "signal": speech_signal,
        "delay": 0,
        "role": "speech",
    }]

    n_bg = rng.integers(*n_bg_sources_range)
    chosen_bg_signals = rng.choice(background_signals, size=n_bg, replace=False)
    for sig in chosen_bg_signals:
        sources.append({
            "pos": _polar_to_pos(
                r=rng.uniform(*bg_dist_range),
                theta=rng.uniform(0, 2*np.pi),
                height=source_height,
            ),
            "signal": sig,
            "delay": 0,
            "role": "background",
        })

    # ReSpeaker XVF3800 geometry
    mic_locs = np.c_[
        [0.033, -0.033, mic_height],
        [0.033,  0.033, mic_height],
        [-0.033,  0.033, mic_height],
        [-0.033, -0.033, mic_height]
    ]

    return sources, mic_locs

def _polar_to_pos(r, theta, height):
    return [r * np.cos(theta), r * np.sin(theta), height]

'''
sources, mic_locs = generate_scene(_,_, speech_dist_range=(1.0, 3.0), bg_dist_range= (1.0, 8.0), n_bg_sources_range= (1,4), mic_height= 1.2, source_height= 1.6, rng= np.random.default_rng(seed=42))
snr_range = (-5,20)
snr = np.random.default_rng(seed=42).uniform(snr_range)
print(snr)
'''