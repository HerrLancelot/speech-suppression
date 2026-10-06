"""
Raum-/Szenen-Aufbau und Simulation. 
"""

import numpy as np
import pyroomacoustics as pra

import audio_prep
from splitting import CATEGORY_DIST_RANGES


def initialize_room(room_dim, fs, sound_sources, mic_locations, floor_material):
    materials = {
        'floor':   floor_material,
        'ceiling': pra.Material(energy_absorption=1.0),
        'east':    pra.Material(energy_absorption=1.0),
        'west':    pra.Material(energy_absorption=1.0),
        'north':   pra.Material(energy_absorption=1.0),
        'south':   pra.Material(energy_absorption=1.0),
    }

    room = pra.ShoeBox(
        room_dim,
        fs=fs,
        materials=materials,
        max_order=1,          # nur Direktpfad + einfache Reflexion ueber den Boden
        air_absorption=True,
    )

    room_center = np.array([room_dim[0] / 2, room_dim[1] / 2, 0])

    def to_room_coords(local_pos):
        return (np.array(local_pos) + room_center).tolist()

    mic_locs = mic_locations.copy()
    mic_locs[0] += room_center[0]
    mic_locs[1] += room_center[1]
    room.add_microphone_array(mic_locs)

    for pos, signal, delay in sound_sources:
        room.add_source(to_room_coords(pos), signal=signal, delay=delay)

    return room


def simulate(room, sound_sources, target_snr_db, ref_mic_idx=0, target_len=None):
    premix = room.simulate(return_premix=True)  # shape: (n_sources, n_mics, n_samples)

    speech_idx = [i for i, s in enumerate(sound_sources) if s["role"] == "speech"]
    background_idx = [i for i, s in enumerate(sound_sources) if s["role"] == "background"]

    speech_multi = premix[speech_idx].sum(axis=0)        # (n_mics, n_samples)
    background_multi = premix[background_idx].sum(axis=0)

    scale = audio_prep.snr_scale_factor(
        speech_multi[ref_mic_idx], background_multi[ref_mic_idx], target_snr_db
    )
    background_multi = background_multi * scale

    mixture = speech_multi + background_multi
    speech_target = speech_multi[ref_mic_idx]
    background_target = background_multi[ref_mic_idx]

    if target_len is not None:
        mixture = mixture[:, :target_len]
        speech_target = speech_target[:target_len]
        background_target = background_target[:target_len]

    achieved_snr_db = 20 * np.log10(
        audio_prep.rms(speech_target) / audio_prep.rms(background_target)
    )
    peaks, exceeds_unit_range = audio_prep.peak_diagnostics(
        mixture, speech_target, background_target
    )

    return mixture, speech_target, background_target, achieved_snr_db, peaks, exceeds_unit_range


def _polar_to_pos(r, theta, height):
    return [r * np.cos(theta), r * np.sin(theta), height], r, theta


def generate_scene(speech_entry, background_entries,
                    speech_dist_range, n_bg_sources_range,
                    mic_height, source_height, rng,
                    default_bg_dist_range=(1.0, 8.0)):
    """
    speech_entry: dict mit mind. "signal", "file", "speaker_id"
    background_entries: Liste von dicts mit "signal", "file", "corpus",
                         "category" (bereits geladene/vorbereitete Signale)

    Nutzt CATEGORY_DIST_RANGES fuer die Hintergrund-Platzierung; Kategorien
    ohne Eintrag dort fallen auf default_bg_dist_range zurueck.
    """
    speech_pos, speech_r, speech_theta = _polar_to_pos(
        r=rng.uniform(*speech_dist_range),
        theta=rng.uniform(0, 2 * np.pi),
        height=source_height,
    )

    sources = [{
        "pos": speech_pos,
        "distance": speech_r,
        "azimuth": speech_theta,
        "signal": speech_entry["signal"],
        "delay": 0,
        "role": "speech",
        "file": speech_entry["file"],
        "speaker_id": speech_entry.get("speaker_id"),
        "corpus": speech_entry.get("corpus", "speech"),
        "category": None,
        "text": speech_entry.get("text"),
    }]

    n_bg = rng.integers(*n_bg_sources_range)
    n_bg = min(n_bg, len(background_entries))  # nicht mehr ziehen als vorhanden
    chosen_indices = rng.choice(len(background_entries), size=n_bg, replace=False)

    for idx in chosen_indices:
        entry = background_entries[idx]
        dist_range = CATEGORY_DIST_RANGES.get(entry.get("category"), default_bg_dist_range)
        pos, r, theta = _polar_to_pos(
            r=rng.uniform(*dist_range),
            theta=rng.uniform(0, 2 * np.pi),
            height=source_height,
        )
        sources.append({
            "pos": pos,
            "distance": r,
            "azimuth": theta,
            "signal": entry["signal"],
            "delay": 0,
            "role": "background",
            "file": entry["file"],
            "speaker_id": None,
            "corpus": entry.get("corpus"),
            "category": entry.get("category"),
            "scad_clean_label": entry.get("scad_clean_label"),
            "clip_type": entry.get("clip_type"),
            "onset_s": entry.get("onset_s"),
            "text": None,
        })

    return sources
