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
WALL_MAX_ORDER = 2       # mit Wand: Boden, Wand, Boden+Wand (Wand-Boden-Ecke)


def wall_local_limit(wall, margin=0.5):
    """Zulaessiger Halbraum fuer Quellen (lokale Koordinaten um das Array):
    Rueckgabe (achse, vorzeichen, limit) mit vorzeichen * pos[achse] <= limit,
    d.h. alle Quellen liegen auf der Array-Seite der Wand (mind. `margin` m
    Abstand). None, wenn keine Wand."""
    if wall is None:
        return None
    axis = 0 if wall["side"] in ("east", "west") else 1
    sign = 1 if wall["side"] in ("east", "north") else -1
    return axis, sign, wall["distance"] - margin


def initialize_room(room_dim, fs, sound_sources, mic_locations, floor_material, wall=None):
    """wall: None (alle Waende absorbierend) oder dict(side="east"|"west"|"north"|
    "south", distance=Abstand Array->Wand in m, absorption=Energie-Absorption 0..1).
    Das Array wird dann nicht in der Raummitte, sondern `distance` vor der Wand
    platziert; die uebrigen Waende bleiben absorbierend (Freifeld)."""
    materials = {
        'floor':   floor_material,
        'ceiling': pra.Material(energy_absorption=1.0),
        'east':    pra.Material(energy_absorption=1.0),
        'west':    pra.Material(energy_absorption=1.0),
        'north':   pra.Material(energy_absorption=1.0),
        'south':   pra.Material(energy_absorption=1.0),
    }
    max_order = MAX_ORDER

    # Ursprung des lokalen Koordinatensystems (= Array-Mitte in Raumkoordinaten)
    mic_origin = np.array([room_dim[0] / 2, room_dim[1] / 2, 0.0])
    if wall is not None:
        side, d = wall["side"], wall["distance"]
        materials[side] = pra.Material(energy_absorption=wall["absorption"])
        max_order = WALL_MAX_ORDER
        if side == "east":
            mic_origin[0] = room_dim[0] - d
        elif side == "west":
            mic_origin[0] = d
        elif side == "north":
            mic_origin[1] = room_dim[1] - d
        elif side == "south":
            mic_origin[1] = d

    room = pra.ShoeBox(
        room_dim,
        fs=fs,
        materials=materials,
        max_order=max_order,
        air_absorption=AIR_ABSORPTION,
    )

    def to_room_coords(local_pos):
        return (np.array(local_pos) + mic_origin).tolist()

    mic_locs = mic_locations.copy()
    mic_locs[0] += mic_origin[0]
    mic_locs[1] += mic_origin[1]
    room.add_microphone_array(mic_locs)

    # Parameter fuer bewegte Quellen: dieselbe Raumkonfiguration, damit die
    # RIRs entlang der Bahn zu den statischen Quellen passen (moving_sources.py).
    # "room_center" heisst historisch so, ist hier der lokale Ursprung (Array-Mitte).
    room.moving_cfg = dict(room_dim=room_dim, fs=fs, materials=materials,
                           max_order=max_order, air_absorption=AIR_ABSORPTION,
                           mic_locs=mic_locs, room_center=mic_origin)

    # sound_sources: nur STATISCHE Quellen (pos, signal, delay). Bewegte
    # Sprecher (source["velocity"] != None) rendert simulate() separat.
    for pos, signal, delay in sound_sources:
        room.add_source(to_room_coords(pos), signal=signal, delay=delay)

    return room


def simulate(room, sound_sources, target_snr_db, ref_mic_idx=0, target_len=None,
             moving_step_m=0.05, return_all_channels=False):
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
    if target_len is not None:
        mixture = mixture[:, :target_len]
        speech_multi = speech_multi[:, :target_len]
        background_multi = background_multi[:, :target_len]

    speech_target = speech_multi[ref_mic_idx]
    background_target = background_multi[ref_mic_idx]

    # gleiche (aktive-Anteile-)Definition wie beim Skalieren
    achieved_snr_db = 20 * np.log10(
        audio_prep.active_rms(speech_target, fs) / audio_prep.active_rms(background_target, fs)
    )
    peaks, exceeds_unit_range = audio_prep.peak_diagnostics(
        mixture, speech_target, background_target
    )

    if return_all_channels:
        return mixture, speech_multi, background_multi, achieved_snr_db, peaks, exceeds_unit_range
    return mixture, speech_target, background_target, achieved_snr_db, peaks, exceeds_unit_range


def _polar_to_pos(r, theta, height, wall_limit=None):
    """Polar -> lokale kartesische Position. Mit wall_limit (siehe
    wall_local_limit): liegt die Position hinter der Wand, wird die betroffene
    Koordinate am Array gespiegelt (Abstand r und Hoehe bleiben, kein
    zusaetzlicher RNG-Verbrauch -> Szene bleibt zur Wand-losen Variante
    vergleichbar). Der Azimut wird dann entsprechend neu berechnet."""
    x, y = r * np.cos(theta), r * np.sin(theta)
    if wall_limit is not None:
        axis, sign, limit = wall_limit
        c = [x, y]
        if sign * c[axis] > limit:
            c[axis] = -c[axis]
            x, y = c
            theta = float(np.arctan2(y, x) % (2 * np.pi))
    return [x, y, height], r, theta


def _apply_edge_fade(segment, fs, fade_ms=8):
    """Kurzer Fade an beiden Enden, verhindert Klick-Artefakte am Schnitt."""
    fade_len = min(int(fs * fade_ms / 1000), len(segment) // 2)
    window = np.ones(len(segment))
    ramp = 0.5 * (1 - np.cos(np.linspace(0, np.pi, fade_len)))
    window[:fade_len] *= ramp
    window[-fade_len:] *= ramp[::-1]
    return segment * window


def _diffuse_sources(entry, bg_id, rng_d, k_range, dist_range, height_range, wall_limit):
    """Ein bed als diffuses Feld: k dekorrelierte Kopien auf einem (jitterigen)
    Ring um das Array, je Quelle eigener Abstand/eigene Hoehe."""
    k = int(rng_d.integers(*k_range))
    copies = audio_prep.decorrelated_copies(entry["signal"], k, len(entry["signal"]), rng_d)
    az0 = rng_d.uniform(0, 2 * np.pi)
    out = []
    for i in range(k):
        theta = az0 + 2 * np.pi * (i + rng_d.uniform(-0.25, 0.25)) / k
        pos, r, th = _polar_to_pos(
            r=rng_d.uniform(*dist_range), theta=theta,
            height=rng_d.uniform(*height_range), wall_limit=wall_limit)
        out.append({
            "pos": pos, "distance": r, "azimuth": th,
            "signal": copies[i], "delay": 0, "role": "background", "velocity": None,
            "file": entry["file"], "speaker_id": None,
            "corpus": entry.get("corpus"), "category": entry.get("category"),
            "scad_clean_label": entry.get("scad_clean_label"),
            "clip_type": entry.get("clip_type"), "onset_s": entry.get("onset_s"),
            "text": None,
            "bg_id": bg_id, "diffuse": True, "diffuse_idx": i, "diffuse_n": k,
        })
    return out


def generate_scene(speech_entry=None, speech_entries=None, background_entries=None,
                    speech_dist_range=(1.0, 3.0), n_bg_sources_range=(1, 4),
                    mic_height=1.2, source_height=1.6, rng=None,
                    default_bg_dist_range=(1.0, 8.0),
                    simulate_conversation=False,
                    n_conversation_positions=2,
                    turn_gap_range=(0.1, 0.5),
                    fs=16000,
                    target_len_s=None,
                    moving=False, move_rng=None, speed_range=(0.1, 0.5),
                    require_bed=True,
                    diffuse_bed=False, diffuse_rng=None,
                    n_diffuse_range=(8, 17), diffuse_dist_range=(4.0, 12.0),
                    wall_limit=None):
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
                         "category", "clip_type" (bereits geladene/vorbereitete Signale)

    moving: alle Sprecher der Szene bewegen sich auf einer Geraden
        (Geschwindigkeit/Richtung aus move_rng, getrennt von rng, damit die
        restliche Szene bei gleichem Seed identisch zur statischen bleibt;
        Bahn bleibt im Bereich speech_dist_range). source["velocity"] = [vx, vy, 0]
        in m/s, bei statischen Quellen None.

    require_bed: der erste Hintergrund ist IMMER ein Dauerhintergrund
        (clip_type "bed"); die restlichen n_bg-1 werden beliebig (bed oder event)
        aus den uebrigen Kandidaten gezogen. Jede Szene hat damit mind. einen
        bed (n_bg_sources_range sollte min >= 1 sein).
    diffuse_bed: der erste bed wird als diffuses Feld gerendert (k Quellen, siehe
        _diffuse_sources) statt als Punktquelle. Alle uebrigen Hintergruende
        bleiben Punktquellen. diffuse_rng: eigener Generator (ersetzt die
        Platzierungs-Draws des Beds; die Draws der Punktquelle werden trotzdem
        gemacht, damit die uebrigen Hintergruende zur nicht-diffusen Variante
        identisch bleiben).
    wall_limit: Ergebnis von wall_local_limit(); Quellen hinter der Wand werden
        gespiegelt (siehe _polar_to_pos).
    Jede Hintergrundquelle traegt "bg_id" (logischer Hintergrund; alle Kopien eines
    diffusen beds teilen sich die bg_id) und "diffuse" (bool).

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
                wall_limit=wall_limit,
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
            wall_limit=wall_limit,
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

    n_bg = max(int(rng.integers(*n_bg_sources_range)), 1)
    n_bg = min(n_bg, len(background_entries))  # nicht mehr ziehen als vorhanden
    if require_bed:
        bed_idx = [i for i, e in enumerate(background_entries)
                   if e.get("clip_type", "bed") == "bed"]
        if not bed_idx:
            raise ValueError("require_bed=True, aber unter den Kandidaten ist kein bed")
        primary = int(rng.choice(bed_idx))
        rest = [i for i in range(len(background_entries)) if i != primary]
        n_rest = min(n_bg - 1, len(rest))
        extra = rng.choice(rest, size=n_rest, replace=False) if n_rest > 0 else []
        chosen_indices = [primary] + [int(i) for i in extra]
    else:
        chosen_indices = [int(i) for i in
                          rng.choice(len(background_entries), size=n_bg, replace=False)]

    for bg_id, idx in enumerate(chosen_indices):
        entry = background_entries[idx]
        dist_range = CATEGORY_DIST_RANGES.get(entry.get("category"), default_bg_dist_range)
        # Hoehe je Kategorie; ohne Eintrag feste source_height (uniform(a, a) == a)
        height_range = CATEGORY_HEIGHT_RANGES.get(entry.get("category"),
                                                  (source_height, source_height))
        pos, r, theta = _polar_to_pos(
            r=rng.uniform(*dist_range),
            theta=rng.uniform(0, 2 * np.pi),
            height=rng.uniform(*height_range),
            wall_limit=wall_limit,
        )
        if diffuse_bed and bg_id == 0 and entry.get("clip_type", "bed") == "bed":
            # Punktposition oben nur gezogen, um den rng im Gleichschritt zu halten
            sources.extend(_diffuse_sources(
                entry, bg_id, diffuse_rng if diffuse_rng is not None else rng,
                n_diffuse_range, diffuse_dist_range, height_range, wall_limit))
            continue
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
            "bg_id": bg_id,
            "diffuse": False,
        })

    return sources