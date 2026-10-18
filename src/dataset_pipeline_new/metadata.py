"""
Schreibt pro generiertem Sample eine JSON-Zeile in eine
Split-spezifische .jsonl-Datei
"""

import json
from pathlib import Path


def _to_jsonable(obj):
    """Rekursiv Numpy-Arrays/Skalare in reine Python-/JSON-Typen umwandeln."""
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if hasattr(obj, "tolist"):  # numpy array oder numpy scalar
        return obj.tolist()
    return obj


def save_metadata(out_dir, split, sample_id, room_dim, floor_absorption,
                   fs, target_len, target_snr_db, achieved_snr_db,
                   peaks, exceeds_unit_range, sources, output_paths,
                   corpus_batch, seed):
    # Szenen-Flags aus den tatsaechlich verwendeten Quellen ableiten
    n_speech = sum(1 for s in sources if s["role"] == "speech")
    bg = [s for s in sources if s["role"] == "background"]

    entry = {
        "sample_id": sample_id,
        "split": split,
        "corpus_batch": corpus_batch,
        "seed": seed,
        "room_dim": list(room_dim),
        "floor_absorption": _to_jsonable(floor_absorption),
        "fs": fs,
        "target_len": target_len,
        "target_snr_db": float(target_snr_db),
        "achieved_snr_db": float(achieved_snr_db),
        "peaks": peaks,
        "exceeds_unit_range": bool(exceeds_unit_range),
        # Szenen-Flags fuer die spaetere Auswertung nach Bedingung
        "is_conversation": n_speech > 1,
        "n_speech_turns": n_speech,
        "n_bg_sources": len(bg),
        "n_bg_events": sum(1 for s in bg if s.get("clip_type") == "event"),
        "n_bg_beds": sum(1 for s in bg if s.get("clip_type") == "bed"),
        # bewegte Sprecher: True, wenn mindestens ein Sprecher eine Geschwindigkeit hat
        "is_moving": any(s["role"] == "speech" and s.get("velocity") is not None for s in sources),
        "sources": [
            {
                "role": s["role"],
                "file": s["file"],
                "speaker_id": s.get("speaker_id"),
                "corpus": s.get("corpus"),
                "category": s.get("category"),
                "scad_clean_label": s.get("scad_clean_label"),
                "clip_type": s.get("clip_type"),
                "onset_s": s.get("onset_s"),
                "text": s.get("text"),
                "turn_idx": s.get("turn_idx"),
                "position_slot": s.get("position_slot"),
                "position": s["pos"],
                "distance": s["distance"],
                "azimuth": s["azimuth"],
                "delay": s["delay"],
                "velocity": s.get("velocity"),   # [vx, vy, vz] in m/s, None = statisch
            }
            for s in sources
        ],
        "output_paths": output_paths,
    }

    out_path = Path(out_dir) / f"{split}_metadata.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")