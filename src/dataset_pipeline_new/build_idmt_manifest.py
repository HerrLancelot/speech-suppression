"""
build_idmt_manifest.py

Baut idmt_manifest.csv (Spalten path, split, kind, exclude -- das Format,
das splitting.load_idmt_entries() erwartet) aus:
  - idmt_meta_vad.csv         (alle Dateien + Metadaten + speech_frac aus dem VAD-Test)
  - eusipco_2021_train.txt    (offizielle Train-Dateien)
  - eusipco_2021_test.txt     (offizielle Test-Dateien)

Split-Logik (siehe splitting.resolve_idmt_split):
  offizieller Test bleibt Test; ganzer Ort Fraunhofer-IDMT -> val;
  Dateien ausserhalb der offiziellen Listen (v.a. BG-Clips) erben den
  Mehrheits-Split ihres Ortes.

Aufruf:
    python src/dataset_pipeline_new/build_idmt_manifest.py --audio_root ./data/noise/idmt_traffic/IDMT_Traffic/audio \
        --meta ./data/noise/idmt_traffic/IDMT_Traffic/annotation/idmt_meta_vad.csv --train_txt ./data/noise/idmt_traffic/IDMT_Traffic/annotation/eusipco_2021_train.txt \
        --test_txt ./data/noise/idmt_traffic/IDMT_Traffic/annotation/eusipco_2021_test.txt --out idmt_manifest.csv

"""

import argparse
from pathlib import Path

import pandas as pd

from splitting import resolve_idmt_split


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--audio_root", required=True,
                   help="Wurzel der IDMT-Audiodateien (wird rekursiv nach .wav durchsucht)")
    p.add_argument("--meta", default="idmt_meta_vad.csv")
    p.add_argument("--train_txt", default="eusipco_2021_train.txt")
    p.add_argument("--test_txt", default="eusipco_2021_test.txt")
    p.add_argument("--out", default="idmt_manifest.csv")
    p.add_argument("--max_speech_frac", type=float, default=0.0,
                   help="Clips mit speech_frac > diesem Wert werden als exclude markiert. "
                        "Auf die Schwelle aus dem VAD-Test abstimmen.")
    return p.parse_args()


def read_stems(txt_path):
    """Dateinamen-Liste -> Menge von Stems (robust gegen Pfade/Endungen)."""
    with open(txt_path, encoding="utf-8") as f:
        return {Path(line.strip()).stem for line in f if line.strip()}


def main():
    args = parse_args()
    df = pd.read_csv(args.meta)
    df["stem"] = df["file"].map(lambda x: Path(x).stem)

    train_stems = read_stems(args.train_txt)
    test_stems = read_stems(args.test_txt)
    overlap = train_stems & test_stems
    if overlap:
        print(f"Warnung: {len(overlap)} Dateien stehen in Train UND Test (z.B. {next(iter(overlap))})")

    df["official"] = "none"
    df.loc[df["stem"].isin(train_stems), "official"] = "train"
    df.loc[df["stem"].isin(test_stems), "official"] = "test"

    print("\nbg x official (zur Kontrolle, ob 'none' hauptsaechlich BG-Clips sind):")
    print(pd.crosstab(df["bg"], df["official"]))

    # Mehrheits-Split pro Ort aus den offiziell gelabelten Clips (Fallback fuer "none")
    labeled = df[df["official"] != "none"]
    location_default = (
        labeled.groupby("location")["official"]
        .agg(lambda s: s.value_counts().idxmax())
        .to_dict()
    )
    print("\nLocation-Default fuer 'none'-Clips:", location_default)

    df["split"] = [
        resolve_idmt_split(loc, off, location_default.get(loc))
        for loc, off in zip(df["location"], df["official"])
    ]
    n_dropped = df["split"].isna().sum()
    if n_dropped:
        print(f"{n_dropped} Dateien ohne Split (Ort ohne gelabelte Clips) werden verworfen.")
    df = df[df["split"].notna()].copy()

    # Nur SE-Mikrofon verwenden, ME-Dateien ignorieren
    index = {
        p.name: p
        for p in Path(args.audio_root).rglob("*.wav")
        if "_SE_" in p.name
    }

    # Meta-CSV ebenfalls auf SE-Dateien beschränken
    df = df[df["file"].str.contains("_SE_", na=False)].copy()

    df["path"] = df["file"].map(
        lambda n: str(index[n]) if n in index else None
    )
    n_missing = df["path"].isna().sum()
    if n_missing:
        print(f"Warnung: {n_missing} Dateien aus der Meta-CSV nicht unter {args.audio_root} gefunden, werden verworfen.")
    df = df[df["path"].notna()].copy()

    df["kind"] = df["bg"].astype(str).str.lower().map({"true": "bg"}).fillna("vehicle_event")
    df["exclude"] = df["speech_frac"] > args.max_speech_frac

    # Leakage-Check: dasselbe Event (alle Mikrofone/Kanaele) darf nur in EINEM Split liegen
    split_sets = {s: set(g["event_id"]) for s, g in df.groupby("split")}
    names = list(split_sets)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            shared = split_sets[names[i]] & split_sets[names[j]]
            if shared:
                print(f"Warnung: {len(shared)} event_ids in '{names[i]}' UND '{names[j]}' "
                      f"(z.B. {next(iter(shared))})")

    out = df[["path", "split", "kind", "exclude", "location", "session", "official", "event_id"]]
    out.to_csv(args.out, index=False)

    print(f"\nGeschrieben: {args.out}")
    print("Clips pro split/kind (ohne exclude):")
    print(out[~out["exclude"]].groupby(["split", "kind"]).size().unstack(fill_value=0))
    print(f"Ausgeschlossen wegen Sprache (speech_frac > {args.max_speech_frac}): {int(out['exclude'].sum())}")


if __name__ == "__main__":
    main()