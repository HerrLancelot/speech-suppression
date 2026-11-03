#!/usr/bin/env python
"""
generate_scad_eval.py -- SCAD-Eval-Set fuer die BEATs-Genauigkeitsmetrik (Tailleur et al.)

Liegt neben generate_dataset.py und nutzt dessen Pools, Konstanten und Hilfsfunktionen; an generate_dataset.py
selbst aendert sich nichts. Pro Szene:
  - GENAU EINE Hintergrundquelle: ein SCAD-getaggter SONYC-Clip (Label = scad_clean_label, AudioSet-Name)
  - Sprache aus LibriSpeech test-clean (speech_pool["scad_holdout"]); Einzelsprecher nur mit Aeusserungen
    <= 10 s (sonst schneidet prepare_speech() das Satzende ab), Gespraech wie im Haupt-Testset (2 Turns <= 4 s)
  - fester SNR (Standard +6 dB, wie im Paper), gleiche Raum-/Mikrofonsimulation wie dein Test-Set
  - Labels ausbalanciert (Sample i -> Label i % L, Bedingung (i // L) % 4), Clips reihum ohne Wiederholung,
    solange genug Clips vorhanden sind
Pro Sample entstehen:
  <id>_mixture.wav     4 Kanaele, Szene mit Sprache          -> in die Anonymisierung
  <id>_control.wav     4 Kanaele, dieselbe Szene OHNE Sprache (Pegel wie in der Mischung)
                       -> Gruppe-0-Kontrolle, durch dieselbe Pipeline schicken
  <id>_speech.wav / <id>_background.wav   Targets (Referenzkanal, mono) wie im Haupt-Testset
  scad_eval_labels.csv  Zuordnung Sample -> Label, Clip, Pool (holdout/test), strict-Flag, Bedingung

Aufruf (im Ordner von generate_dataset.py, gleiche Umgebung wie dort):
  python generate_scad_eval.py --per-label 40 --clips-json scad_eval_clips.json
  python generate_scad_eval.py --per-label 40 --clips-json scad_eval_clips.json --diffuse   # gepaartes diffuses Set
"""
import argparse
import csv
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.io import wavfile

CONDITIONS = [{"conversation": c, "moving": m} for m in (False, True) for c in (False, True)]  # 4 Bedingungen


def plan_assignments(clips, per_label, seed, seed_fn):
    """Deterministische Zuordnung (Label, Clip) je Sample. Unabhaengig vom Szenen-RNG, damit das diffuse
    Zweitset (gleiche Seeds) dieselben Clips bekommt."""
    rng = np.random.default_rng(seed_fn(seed, "scad_eval:assign"))
    by_label = defaultdict(list)
    for c in sorted(clips, key=lambda c: c["file"]):
        by_label[c["scad_clean_label"]].append(c)
    labels = sorted(by_label)
    orders = {}
    for lab in labels:
        idx, seq = np.arange(len(by_label[lab])), []
        while len(seq) < per_label:                      # gemischte Durchlaeufe -> Clips gleich oft benutzt
            seq += [int(j) for j in rng.permutation(idx)]
        orders[lab] = [by_label[lab][j] for j in seq[:per_label]]
    plan = [(lab, orders[lab][k]) for k in range(per_label) for lab in labels]
    return labels, plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-label", type=int, default=40, help="Szenen pro Label (Vielfaches von 4)")
    ap.add_argument("--snr-range", nargs=2, type=float, default=[6.0, 6.0], metavar=("LO", "HI"),
                    help="Standard: fest +6 dB; z. B. '-5 15' fuer einen SNR-Bereich")
    ap.add_argument("--pools", nargs="+", default=["holdout", "test"], choices=["holdout", "test"])
    ap.add_argument("--clips-json", default=None,
                    help="Ausgabe von scad_eval_candidates.py; Clips darin erhalten strict=True (nur Markierung)")
    ap.add_argument("--diffuse", action="store_true", help="primaeres Bed als diffuses Feld (gepaart zum Punktquellen-Set)")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if a.per_label % len(CONDITIONS):
        raise SystemExit(f"--per-label muss ein Vielfaches von {len(CONDITIONS)} sein (Bedingungen ausbalancieren)")

    import generate_dataset as gd
    import audio_prep
    import initialize_room as ir
    import metadata

    out_root = a.out_dir or gd.OUT_DIR
    name = "scad_eval_diffuse" if a.diffuse else "scad_eval"
    out_audio = Path(out_root) / name
    meta_path = Path(out_root) / f"{name}_metadata.jsonl"
    if meta_path.exists() or out_audio.exists():
        if not a.overwrite:
            raise SystemExit(f"{meta_path} bzw. {out_audio} existiert schon (--overwrite zum Neuerzeugen)")
        meta_path.unlink(missing_ok=True)
        shutil.rmtree(out_audio, ignore_errors=True)

    speech_pool, conversation_pool, background_pool = gd.build_pools()
    single = [e for e in speech_pool["scad_holdout"]
              if e.get("duration_s") is not None and e["duration_s"] <= gd.TARGET_LEN_SEC]
    conv = conversation_pool["scad_holdout"]
    print(f"Sprache: {len(single)} Einzel-Aeusserungen <= {gd.TARGET_LEN_SEC:.0f} s, {len(conv)} Gespraechs-Turns")

    clips, seen = [], set()
    for src, tag in (("scad_holdout", "holdout"), ("test", "test")):
        if tag not in a.pools:
            continue
        for e in background_pool[src]:
            if e["corpus"] == "sonyc" and e.get("scad_clean_label") and Path(e["file"]).name not in seen:
                seen.add(Path(e["file"]).name)
                clips.append({**e, "pool": tag})
    strict = set()
    if a.clips_json:
        d = json.load(open(a.clips_json))
        strict = {x["file"] for pool in d.values() for x in pool}
    print("Clips je Label und Pool:", dict(sorted(Counter((c["scad_clean_label"], c["pool"]) for c in clips).items())))

    labels, plan = plan_assignments(clips, a.per_label, gd.GLOBAL_SEED, gd.sample_seed)
    short = {l: n for l, n in Counter(c["scad_clean_label"] for c in clips).items() if n < a.per_label}
    if short:
        print(f"HINWEIS: weniger Clips als Szenen pro Label, Clips werden wiederholt: {short}")
    L, n_total = len(labels), len(plan)
    print(f"{n_total} Szenen, {L} Labels, SNR {a.snr_range}, diffus={a.diffuse}")

    out_audio.mkdir(parents=True, exist_ok=True)
    label_csv = Path(out_root) / f"{name}_labels.csv"
    fields = ["sample_id", "label", "bg_file", "bg_pool", "strict", "is_conversation", "is_moving",
              "is_diffuse", "target_snr_db", "achieved_snr_db", "mixture", "control"]
    with open(label_csv, "w", newline="") as fh:
        csv.DictWriter(fh, fieldnames=fields, lineterminator="\n").writeheader()

    for i, (label, clip) in enumerate(plan):
        sample_id = f"{name}_{i:06d}"
        seed_id = f"scad_eval_{i:06d}"              # gleicher Seed fuer scad_eval und scad_eval_diffuse
        seed = gd.sample_seed(gd.GLOBAL_SEED, seed_id)
        rng = np.random.default_rng(seed)
        rng_move = np.random.default_rng(gd.sample_seed(gd.GLOBAL_SEED, seed_id + ":move"))
        rng_diff = np.random.default_rng(gd.sample_seed(gd.GLOBAL_SEED, seed_id + ":diffuse"))
        cond = CONDITIONS[(i // L) % len(CONDITIONS)]
        is_conversation = bool(cond["conversation"]) and len(conv) >= 2

        if is_conversation:
            turn_idx = rng.choice(len(conv), size=2, replace=False)
            speech_entries_for_scene = [gd.load_speech_entry(conv[j], rng, conversation=True) for j in turn_idx]
            speech_entry = None
        else:
            speech_entry = gd.load_speech_entry(single[rng.integers(0, len(single))], rng)
            speech_entries_for_scene = None

        bg = gd.load_background_entry(clip, rng)    # genau ein Kandidat -> er ist der Hintergrund
        sources = ir.generate_scene(
            speech_entry=speech_entry, speech_entries=speech_entries_for_scene, background_entries=[bg],
            speech_dist_range=gd.SPEECH_DIST_RANGE, n_bg_sources_range=(1, 2),
            mic_height=gd.MIC_HEIGHT, source_height=gd.SOURCE_HEIGHT, rng=rng,
            default_bg_dist_range=gd.DEFAULT_BG_DIST_RANGE, simulate_conversation=is_conversation,
            n_conversation_positions=gd.N_CONVERSATION_POSITIONS, fs=gd.TARGET_SR,
            target_len_s=gd.TARGET_LEN_SEC, moving=bool(cond["moving"]), move_rng=rng_move,
            speed_range=gd.MOVING_SPEED_RANGE, require_bed=True, diffuse_bed=a.diffuse, diffuse_rng=rng_diff,
            n_diffuse_range=gd.DIFFUSE_N_SOURCES_RANGE, diffuse_dist_range=gd.DIFFUSE_DIST_RANGE,
            wall_limit=None,
        )
        floor_material = rng.choice(list(gd.FLOOR_MATERIALS.values()))
        room = ir.initialize_room(
            room_dim=gd.ROOM_DIM, fs=gd.TARGET_SR,
            sound_sources=[(s["pos"], s["signal"], s["delay"]) for s in sources if s["velocity"] is None],
            mic_locations=gd.MIC_LOCS_TEMPLATE, floor_material=floor_material, wall=None,
        )
        target_snr_db = float(rng.uniform(*a.snr_range))
        mixture, speech_all, bg_all, achieved, peaks, exceeds = ir.simulate(
            room, sources, target_snr_db=target_snr_db, ref_mic_idx=0, target_len=gd.TARGET_LEN,
            moving_step_m=gd.MOVING_STEP_M, return_all_channels=True,
        )

        paths = audio_prep.save_sample(sample_id, mixture, speech_all[0], bg_all[0], out_audio, gd.TARGET_SR)
        control_path = out_audio / f"{sample_id}_control.wav"      # 4 Kanaele, gleicher Hintergrundpegel, keine Sprache
        wavfile.write(str(control_path), gd.TARGET_SR, bg_all.T.astype(np.float32))

        metadata.save_metadata(
            out_dir=out_root, split=name, sample_id=sample_id, room_dim=gd.ROOM_DIM,
            floor_absorption=floor_material.energy_absorption, fs=gd.TARGET_SR, target_len=gd.TARGET_LEN,
            target_snr_db=target_snr_db, achieved_snr_db=achieved, peaks=peaks, exceeds_unit_range=exceeds,
            sources=sources, output_paths=paths, corpus_batch=gd.CORPUS_BATCH, seed=seed, wall=None,
        )
        with open(label_csv, "a", newline="") as fh:
            csv.DictWriter(fh, fieldnames=fields, lineterminator="\n").writerow({
                "sample_id": sample_id, "label": label, "bg_file": Path(clip["file"]).name,
                "bg_pool": clip["pool"], "strict": Path(clip["file"]).name in strict,
                "is_conversation": is_conversation, "is_moving": bool(cond["moving"]),
                "is_diffuse": a.diffuse, "target_snr_db": round(target_snr_db, 3),
                "achieved_snr_db": round(float(achieved), 3), "mixture": paths["mixture"],
                "control": str(control_path)})
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{n_total} Szenen", flush=True)
    print(f"fertig: {out_audio}, Labels: {label_csv}")


if __name__ == "__main__":
    main()