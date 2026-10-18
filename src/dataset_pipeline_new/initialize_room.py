"""
Raum-/Szenen-Aufbau und Simulation. 
"""

import numpy as np
import pyroomacoustics as pra

import audio_prep
import moving_sources
from splitting import CATEGORY_DIST_RANGES, CATEGORY_HEIGHT_RANGES

MAX_ORDER = 1            # nur Direktpfad + einfache Reflexion ueber den Boden
AIR_ABSORPTION = True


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
        max_order=MAX_ORDER,
        air_absorption=AIR_ABSORPTION,
    )

    room_center = np.array([room_dim[0] / 2, room_dim[1] / 2, 0])

    def to_room_coords(local_pos):
        return (np.array(local_pos) + room_center).tolist()

    mic_locs = mic_locations.copy()
    mic_locs[0] += room_center[0]
    mic_locs[1] += room_center[1]
    room.add_microphone_array(mic_locs)

    # Parameter fuer bewegte Quellen: dieselbe Raumkonfiguration, damit die
    # RIRs entlang der Bahn zu den statischen Quellen passen (moving_sources.py).
    room.moving_cfg = dict(room_dim=room_dim, fs=fs, materials=materials,
                           max_order=MAX_ORDER, air_absorption=AIR_ABSORPTION,
                           mic_locs=mic_locs, room_center=room_center)

    # sound_sources: nur STATISCHE Quellen (pos, signal, delay). Bewegte
    # Sprecher (source["velocity"] != None) rendert simulate() separat.
    for pos, signal, delay in sound_sources:
        room.add_source(to_room_coords(pos), signal=signal, delay=delay)

    return room


def simulate(room, sound_sources, target_snr_db, ref_mic_idx=0, target_len=None,
             moving_step_m=0.05):
    """sound_sources: ALLE Quellen der Szene (dicts). Der Raum enthaelt nur die
    statischen; bewegte Sprecher (velocity != None) werden hier gerendert."""
    static_sources = [s for s in sound_sources if s.get("velocity") is None]
    moving = [s for s in sound_sources if s.get("velocity") is not None]

    premix = room.simulate(return_premix=True)  # shape: (n_static, n_mics, n_samples)

    speech_idx = [i for i, s in enumerate(static_sources) if s["role"] == "speech"]
    background_idx = [i for i, s in enumerate(static_sources) if s["role"] == "background"]

    speech_multi = premix[speech_idx].sum(axis=0)        # (n_mics, n_samples)
    background_multi = premix[background_idx].sum(axis=0)

    for s in moving:
        y = moving_sources.render_moving_source(s, room.moving_cfg, step_m=moving_step_m)
        d = int(np.floor(s["delay"] * room.fs))          # wie pyroomacoustics
        need = d + y.shape[1]
        if need > speech_multi.shape[1]:
            pad = ((0, 0), (0, need - speech_multi.shape[1]))
            speech_multi = np.pad(speech_multi, pad)
            background_multi = np.pad(background_multi, pad)
        speech_multi[:, d:need] += y

    # Erst auf Zielleange kuerzen, dann den SNR bestimmen -- sonst zaehlen
    # Anteile mit, die spaeter abgeschnitten werden (z.B. lange Conversation-Turns).
    if target_len is not None:
        speech_multi = speech_multi[:, :target_len]
        background_multi = background_multi[:, :target_len]

    fs = room.fs
    scale = audio_prep.snr_scale_factor(
        speech_multi[ref_mic_idx], background_multi[ref_mic_idx], target_snr_db, fs=fs
    )
    background_multi = background_multi * scale

    mixture = speech_multi + background_multi
    speech_target = speech_multi[ref_mic_idx]
    background_target = background_multi[ref_mic_idx]

    if target_len is not None:
        mixture = mixture[:, :target_len]
        speech_target = speech_target[:target_len]
        background_target = background_target[:target_len]

    # gleiche (aktive-Anteile-)Definition wie beim Skalieren
    achieved_snr_db = 20 * np.log10(
        audio_prep.active_rms(speech_target, fs) / audio_prep.active_rms(background_target, fs)
    )
    peaks, exceeds_unit_range = audio_prep.peak_diagnostics(
        mixture, speech_target, background_target
    )

    return mixture, speech_target, background_target, achieved_snr_db, peaks, exceeds_unit_range


def _polar_to_pos(r, theta, height):
    return [r * np.cos(theta), r * np.sin(theta), height], r, theta


def _apply_edge_fade(segment, fs, fade_ms=8):
    """Kurzer Fade an beiden Enden, verhindert Klick-Artefakte am Schnitt."""
    fade_len = min(int(fs * fade_ms / 1000), len(segment) // 2)
    window = np.ones(len(segment))
    ramp = 0.5 * (1 - np.cos(np.linspace(0, np.pi, fade_len)))
    window[:fade_len] *= ramp
    window[-fade_len:] *= ramp[::-1]
    return segment * window


def generate_scene(speech_entry=None, speech_entries=None, background_entries=None,
                    speech_dist_range=(1.0, 3.0), n_bg_sources_range=(1, 4),
                    mic_height=1.2, source_height=1.6, rng=None,
                    default_bg_dist_range=(1.0, 8.0),
                    simulate_conversation=False,
                    n_conversation_positions=2,
                    turn_gap_range=(0.1, 0.5),
                    fs=16000,
                    target_len_s=None,
                    moving=False, move_rng=None, speed_range=(0.1, 0.5)):
    """
    Nicht-Conversation-Fall: speech_entry (ein dict mit "signal"/"file"/...).
    Conversation-Fall: speech_entries (Liste mehrerer fertig segmentierter
        LibriSpeech-Utterances, je eine pro Turn; Speaker-ID irrelevant,
        kann gleich oder unterschiedlich sein). Jede Utterance ist bereits
        ein sauber geschnittenes Snippet (LibriSpeech selbst schneidet nur
        an Stille/Satzgrenzen) -- es wird NICHT mehr innerhalb eines
        Signals geschnitten, nur noch zwischen Dateien mit zeitlichem
        Abstand (turn_gap_range) alterniert.
    background_entries: Liste von dicts mit "signal", "file", "corpus",
                         "category" (bereits geladene/vorbereitete Signale)

    moving: alle Sprecher der Szene bewegen sich auf einer Geraden
        (Geschwindigkeit/Richtung aus move_rng, getrennt von rng, damit die
        restliche Szene bei gleichem Seed identisch zur statischen bleibt;
        Bahn bleibt im Bereich speech_dist_range). source["velocity"] = [vx, vy, 0]
        in m/s, bei statischen Quellen None.

    Nutzt CATEGORY_DIST_RANGES fuer die Hintergrund-Platzierung; Kategorien
    ohne Eintrag dort fallen auf default_bg_dist_range zurueck.
    """
    if simulate_conversation:
        # feste "Sprecher-Slots" fuer diese Szene, zwischen denen hin- und
        # hergesprungen wird (z.B. 2 Positionen = zwei Gespraechspartner)
        slots = []
        for _ in range(n_conversation_positions):
            pos, r, theta = _polar_to_pos(
                r=rng.uniform(*speech_dist_range),
                theta=rng.uniform(0, 2 * np.pi),
                height=source_height,
            )
            slots.append((pos, r, theta))

        sources = []
        t_cursor = 0.0
        for turn_idx, entry in enumerate(speech_entries):
            if turn_idx > 0 and target_len_s is not None and t_cursor >= target_len_s:
                break
            seg = _apply_edge_fade(entry["signal"], fs)  # guenstige Absicherung, Datei-Raender sind ohnehin meist leise
            pos, r, theta = slots[turn_idx % n_conversation_positions]
            sources.append({
                "pos": pos,
                "distance": r,
                "azimuth": theta,
                "signal": seg,
                "delay": t_cursor,            # Startzeitpunkt des Turns in der Szene
                "role": "speech",
                "file": entry["file"],
                "speaker_id": entry.get("speaker_id"),
                "corpus": entry.get("corpus", "speech"),
                "category": None,
                "text": entry.get("text"),
                "turn_idx": turn_idx,
                "position_slot": turn_idx % n_conversation_positions,
            })
            t_cursor += len(seg) / fs + rng.uniform(*turn_gap_range)
    else:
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

    for s in sources:                      # bisher nur Sprecher
        s["velocity"] = None
        if moving:
            duration = len(s["signal"]) / fs
            if target_len_s is not None:
                duration = min(duration, target_len_s - s["delay"])
            v = moving_sources.sample_linear_motion(
                s["pos"], max(duration, 0.0), move_rng,
                speed_range=speed_range, dist_range=speech_dist_range)
            s["velocity"] = None if v is None else v.tolist()   # None = Fallback statisch

    n_bg = rng.integers(*n_bg_sources_range)
    n_bg = min(n_bg, len(background_entries))  # nicht mehr ziehen als vorhanden
    chosen_indices = rng.choice(len(background_entries), size=n_bg, replace=False)

    for idx in chosen_indices:
        entry = background_entries[idx]
        dist_range = CATEGORY_DIST_RANGES.get(entry.get("category"), default_bg_dist_range)
        # Hoehe je Kategorie; ohne Eintrag feste source_height (uniform(a, a) == a)
        height_range = CATEGORY_HEIGHT_RANGES.get(entry.get("category"),
                                                  (source_height, source_height))
        pos, r, theta = _polar_to_pos(
            r=rng.uniform(*dist_range),
            theta=rng.uniform(0, 2 * np.pi),
            height=rng.uniform(*height_range),
        )
        sources.append({
            "pos": pos,
            "distance": r,
            "azimuth": theta,
            "signal": entry["signal"],
            "delay": 0,
            "role": "background",
            "velocity": None,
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