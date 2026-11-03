#!/usr/bin/env python
"""
scad_eval_candidates.py

Bestandsaufnahme fuer das SCAD-Eval-Set, ohne irgendetwas an deinen Pools oder am Training zu aendern.

1) Holdout: Liegt scad_holdout_files.json vor, wird sie gelesen. Sonst wird der Holdout NEU BERECHNET, exakt wie
   carve_scad_holdout() in generate_dataset.py (gleiche Funktionen aus splitting.py/sonyc_selection.py, gleiche
   Reihenfolge der SONYC-Dateien, StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)), OHNE
   generate_dataset zu importieren (kein pyroomacoustics/librosa noetig). Braucht dann --sonyc-dir.
2) Kandidaten: SCAD-taugliche SONYC-Clips aus dem Holdout und dem offiziellen SONYC-Test-Split.
3) Strenge Zusatzpruefung NUR fuer das Eval-Set (select_clean_sonyc_labels() bleibt unveraendert, weil
   carve_scad_holdout() davon abhaengt): Ein Clip zaehlt als "strict", wenn die ODER-Verknuepfung ueber alle
   Annotatoren genau die Grobkategorie des Labels enthaelt und keine widerspruechliche Feinklasse markiert wurde.
4) Training-Check mit --train-meta (train_metadata.jsonl): Welche SCAD-Clips des offiziellen Train-Splits wurden im
   Training NIE als Quelle benutzt? Bei 16000 Samples ist ein zufaellig ungenutzter Clip extrem unwahrscheinlich;
   die ungenutzten Clips sollten also genau dem Holdout entsprechen, falls das Training mit Carve erzeugt wurde.
   Kommen Holdout-Clips dagegen als Quelle vor, hat das Training sie gesehen.

Aufruf (im Ordner mit splitting.py und sonyc_selection.py):
  python scad_eval_candidates.py \
      --annotations ./data/noise/sonyc/annotations.csv \
      --labelmap ./data/noise/sonyc/labelmap_sonyc_audioset.xlsx \
      --sonyc-dir ./data/noise/sonyc \
      --train-meta dataset_out/train_metadata.jsonl \
      --check-meta dataset_out/val_metadata.jsonl \
      --out scad_eval_clips.json
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

COARSE = ["1_engine_presence", "2_machinery-impact_presence", "3_non-machinery-impact_presence",
          "4_powered-saw_presence", "5_alert-signal_presence", "6_music_presence",
          "7_human-voice_presence", "8_dog_presence"]

# AudioSet-Label -> (Grobkategorie, Feinklassen, die gemeint sind, Feinklassen, die NICHT markiert sein duerfen)
SPEC = {
    "Engine": ("1_engine_presence", [], []),
    "Jackhammer": ("2_machinery-impact_presence", ["2-2_jackhammer_presence"],
                   ["2-1_rock-drill_presence", "2-3_hoe-ram_presence", "2-4_pile-driver_presence",
                    "2-X_other-unknown-impact-machinery_presence"]),
    "Chainsaw": ("4_powered-saw_presence", ["4-1_chainsaw_presence"],
                 ["4-2_small-medium-rotating-saw_presence", "4-3_large-rotating-saw_presence",
                  "4-X_other-unknown-powered-saw_presence"]),
    "Vehicle horn, car horn, honking": ("5_alert-signal_presence", ["5-1_car-horn_presence"],
                                        ["5-2_car-alarm_presence", "5-3_siren_presence",
                                         "5-4_reverse-beeper_presence", "5-X_other-unknown-alert-signal_presence"]),
    "Siren": ("5_alert-signal_presence", ["5-3_siren_presence"],
              ["5-1_car-horn_presence", "5-2_car-alarm_presence", "5-4_reverse-beeper_presence",
               "5-X_other-unknown-alert-signal_presence"]),
    "Music": ("6_music_presence", [], []),
    "Dog": ("8_dog_presence", [], []),
}


def strict_ok(label, marked):
    """marked: Menge der Spalten, die mindestens ein Annotator mit 1 markiert hat."""
    if label not in SPEC:
        return False
    coarse, own_fine, forbidden = SPEC[label]
    if {c for c in COARSE if c in marked} != {coarse}:
        return False
    if own_fine and not any(c in marked for c in own_fine):
        return False
    return not any(c in marked for c in forbidden)


def reconstruct_holdout(annotations, labelmap, sonyc_dir, n_splits=3, seed=42):
    """Wie carve_scad_holdout(): SCAD-getaggte SONYC-Clips des offiziellen Train-Splits, in der Reihenfolge von
    sorted(SONYC_FILES) (Dateien, die in load_sonyc_category_map fehlen = Stimme erkannt, fliegen vorher raus),
    stratifiziert nach Label, gruppiert nach Sensor. Rueckgabe: (holdout-Namen, alle Train-SCAD-Namen)."""
    import numpy as np
    from sklearn.model_selection import StratifiedGroupKFold
    from sonyc_selection import select_clean_sonyc_labels
    from splitting import load_sonyc_category_map, load_sonyc_split_map

    cat = load_sonyc_category_map(annotations)
    split_map = load_sonyc_split_map(annotations)
    scad = select_clean_sonyc_labels(annotations, labelmap)
    sensor = dict(zip(*pd.read_csv(annotations, usecols=["audio_filename", "sensor_id"]).values.T))

    train = [f.name for f in sorted(Path(sonyc_dir).glob("*.wav"))
             if f.name in cat and split_map.get(f.name) == "train" and scad.get(f.name) is not None]
    labels = [scad[n] for n in train]
    groups = [sensor.get(n, n) for n in train]
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    _, hold_pos = next(sgkf.split(np.zeros(len(train)), labels, groups))
    return sorted(train[p] for p in hold_pos), train


def sonyc_sources(meta_path):
    used, n_picks = set(), 0
    for line in open(meta_path):
        for s in json.loads(line)["sources"]:
            if s.get("corpus") == "sonyc":
                used.add(Path(s["file"]).name)
                n_picks += 1
    return used, n_picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--labelmap", required=True)
    ap.add_argument("--holdout-json", default="scad_holdout_files.json",
                    help="wird gelesen, falls vorhanden; sonst neu berechnet und hierhin geschrieben")
    ap.add_argument("--sonyc-dir", default=None, help="Ordner der SONYC-WAVs (fuer die Neuberechnung)")
    ap.add_argument("--reconstruct", action="store_true", help="Holdout auch dann neu berechnen, wenn die JSON existiert")
    ap.add_argument("--train-meta", default=None, help="train_metadata.jsonl des Trainings")
    ap.add_argument("--check-meta", nargs="*", default=[], help="weitere Metadaten fuer den Leakage-Check (z. B. val)")
    ap.add_argument("--out", default="scad_eval_clips.json")
    a = ap.parse_args()

    from sonyc_selection import select_clean_sonyc_labels
    scad_map = select_clean_sonyc_labels(a.annotations, a.labelmap)   # unveraendert, wie im Generator

    ann = pd.read_csv(a.annotations)
    flag_cols = [c for c in ann.columns if c[0].isdigit()]
    marked = ann.groupby("audio_filename")[flag_cols].max()           # 1 = mind. ein Annotator hat es markiert
    marked_sets = {f: set(row.index[row == 1]) for f, row in marked.iterrows()}
    split_of = ann.groupby("audio_filename")["split"].first().to_dict()

    # ------------------------------------------------------------------ Holdout
    train_scad = None
    if Path(a.holdout_json).exists() and not a.reconstruct:
        holdout = set(json.load(open(a.holdout_json)))
        print(f"Holdout aus {a.holdout_json}: {len(holdout)} Dateien")
    else:
        if not a.sonyc_dir:
            raise SystemExit("Holdout-JSON fehlt: --sonyc-dir angeben, dann wird er neu berechnet.")
        hold, train_scad = reconstruct_holdout(a.annotations, a.labelmap, a.sonyc_dir)
        holdout = set(hold)
        json.dump(hold, open(a.holdout_json, "w"), indent=1)
        print(f"Holdout neu berechnet: {len(hold)} von {len(train_scad)} SCAD-Clips des Train-Splits "
              f"(Train-Pool danach: {len(train_scad) - len(hold)} SCAD-Clips) -> {a.holdout_json}")
        print("  Je Label:", dict(sorted(Counter(scad_map[f] for f in hold).items())))
        print("  Vergleiche mit der Zeile '[train] ... (davon N SCAD-tauglich)' bzw. 'SCAD-Holdout: ...' aus deinem "
              "Generator-Log, falls vorhanden.")

    # ------------------------------------------------------------------ Training-Check
    if a.train_meta:
        used, n_picks = sonyc_sources(a.train_meta)
        if train_scad is None:
            if not a.sonyc_dir:
                raise SystemExit("--train-meta braucht --sonyc-dir (Liste der Train-SCAD-Clips).")
            _, train_scad = reconstruct_holdout(a.annotations, a.labelmap, a.sonyc_dir)
        leaked = sorted(holdout & used)
        unused = {f for f in train_scad if f not in used}
        print(f"\n[Training-Check] {a.train_meta}: {n_picks} SONYC-Quellen aus {len(used)} verschiedenen Clips")
        print(f"  Holdout-Clips, die im Training als Quelle vorkommen: {len(leaked)} von {len(holdout)}")
        print(f"  SCAD-Clips des Train-Splits, die im Training NIE vorkommen: {len(unused)} "
              f"(davon im Holdout: {len(unused & holdout)})")
        frac = len(leaked) / max(len(holdout), 1)
        if frac < 0.01 and len(unused & holdout) >= 0.95 * len(holdout):
            print("  => Das Training wurde mit genau diesem Holdout erzeugt: Die Holdout-Clips sind ungesehen.")
        elif frac > 0.5:
            print("  => Das Training hat die Holdout-Clips GESEHEN (Carve war beim Erzeugen nicht aktiv). "
                  "Fuer ungesehene Hintergruende nur --pools test im Generator verwenden.")
        else:
            print("  => Uneindeutig (Holdout teils benutzt). Moegliche Ursache: anderes sklearn, andere Dateiliste/"
                  "Annotationen als beim Training. Nur --pools test ist sicher ungesehen.")

    # ------------------------------------------------------------------ Kandidaten
    pools = {
        "holdout": sorted(f for f in holdout if f in scad_map),
        "test": sorted(f for f in scad_map if split_of.get(f) == "test"),
    }
    stray = sorted(f for f in holdout if f not in scad_map)
    if stray:
        print(f"WARNUNG: {len(stray)} Holdout-Dateien nicht in scad_map (z. B. {stray[0]}) -- "
              f"stimmt annotations.csv/labelmap mit dem Generatorlauf ueberein?")

    result, rows = {}, []
    labels = sorted(SPEC)
    for pool, files in pools.items():
        clean = Counter(scad_map[f] for f in files)
        keep = [f for f in files if strict_ok(scad_map[f], marked_sets.get(f, set()))]
        strict = Counter(scad_map[f] for f in keep)
        result[pool] = [{"file": f, "label": scad_map[f]} for f in keep]
        for lab in labels:
            rows.append({"pool": pool, "label": lab, "scad_clean": clean.get(lab, 0), "strict": strict.get(lab, 0)})
    df = pd.DataFrame(rows)
    print("\nKandidaten je Label (scad_clean = wie im Generator, strict = nach Annotatoren-Pruefung):\n")
    print(df.pivot(index="label", columns="pool", values=["scad_clean", "strict"]).to_string())
    tot = df.groupby("label")[["scad_clean", "strict"]].sum()
    print(f"\ngesamt je Label (holdout + test):\n{tot.to_string()}")
    print(f"\nkleinste Klasse (scad_clean): {tot['scad_clean'].idxmin()} mit {tot['scad_clean'].min()} Clips")

    json.dump(result, open(a.out, "w"), indent=1)
    print(f"\nstrict-Liste geschrieben: {a.out}")

    for meta in a.check_meta:
        used, _ = sonyc_sources(meta)
        both = sorted(used & holdout)
        print(f"Leakage-Check {meta}: {len(both)} Holdout-Clips als Quelle verwendet"
              + (f" (z. B. {both[:3]})" if both else " -> sauber"))


if __name__ == "__main__":
    main()