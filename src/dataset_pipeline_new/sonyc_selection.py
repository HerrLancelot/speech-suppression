"""
sonyc_selection.py

Adaptiert aus deinem select_sonyc-ust.py: waehlt aus den SONYC-UST-
Annotationen nur Dateien mit EINDEUTIGER Einzelkategorie (keine
Mehrfach-Ereignisse), schliesst Dateien mit erkannter menschlicher
Stimme aus, und mapped auf lesbare AudioSet-Namen ueber
labelmap_sonyc_audioset.xlsx.

Unterschied zu deinem Original-Skript: KEINE group-0/1-Aufteilung
(untouched/mixed) -- das wird durch unseren eigenen, deterministischen
train/val/test-Split (splitting.assign_split) ersetzt, der unabhaengig
von dieser Selektion funktioniert.

Ergebnis: ein dict {dateiname: audioset_label}, direkt nutzbar als
sonyc_category_map in splitting.build_background_pool().
"""

import pandas as pd
import numpy as np


DEFAULT_KEPT_COLUMNS = [
    "1_engine_presence", "2-2_jackhammer_presence", "4-1_chainsaw_presence",
    "5-1_car-horn_presence", "5-3_siren_presence", "6_music_presence",
    "7_human-voice_presence", "8_dog_presence",
]
VOICE_COLUMN = "7_human-voice_presence"


def select_clean_sonyc_labels(annotations_csv_path, labelmap_xlsx_path,
                               kept_columns=None, balance_classes=False):
    """
    Gibt ein dict {audio_filename: audioset_label} zurueck -- nur fuer
    Dateien mit genau EINER erkannten Kategorie (ausser Stimme) und OHNE
    erkannte menschliche Stimme.
    """
    kept_columns = kept_columns or DEFAULT_KEPT_COLUMNS
    df = pd.read_csv(annotations_csv_path)

    df = df[[c for c in df.columns if c in kept_columns or not c[0].isdigit()]]

    numeric_columns = [c for c in df.columns if c[0].isdigit()]
    df[numeric_columns] = df[numeric_columns].replace(-1, np.nan)

    # Mehrere Annotatoren pro Datei -> Mittelwert (wie im Original), dann
    # spaeter auf "genau eine 1" geprueft
    grouped = df.groupby("audio_filename")[numeric_columns].mean(numeric_only=True).reset_index()

    # Exakt eine Kategorie muss bei Wert 1 liegen (Rest 0), sonst raus
    grouped = grouped[grouped[numeric_columns].sum(axis=1) == 1]
    grouped["label"] = grouped[numeric_columns].idxmax(axis=1)

    # Dateien, deren einzige erkannte Kategorie "Stimme" ist, raus --
    # UND generell: falls Stimme in kept_columns war, jetzt Spalte entfernen
    grouped = grouped[grouped["label"] != VOICE_COLUMN]

    if balance_classes:
        min_count = grouped["label"].value_counts().min()
        grouped = (
            grouped.groupby("label", group_keys=False)
            .apply(lambda x: x.sample(n=min_count, random_state=42))
        )

    labelmap_df = pd.read_excel(labelmap_xlsx_path)
    labelmap = dict(zip(labelmap_df["labels_sonyc"], labelmap_df["labels_audioset"]))

    category_map = {}
    for _, row in grouped.iterrows():
        audioset_label = labelmap.get(row["label"], row["label"])
        category_map[row["audio_filename"]] = audioset_label

    return category_map
