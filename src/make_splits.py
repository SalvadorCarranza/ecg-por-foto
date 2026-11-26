"""
Paso 2 - Split train / val / test SIN fuga de datos
===================================================
Regla de oro: todas las imágenes de un mismo ECG (y de un mismo paciente) van al mismo split.
Si no, el modelo "ve" en test fotos del mismo trazado que vio en train y las métricas mienten.

  - D0 (PTB-XL): usamos los folds oficiales de PTB-XL (strat_fold), que ya están
    estratificados por diagnóstico y agrupados por paciente.
    Recomendación de los autores: folds 1-8 train, 9 val, 10 test (9 y 10 tienen etiquetas
    validadas por cardiólogos).
  - D1: no trae ID de paciente -> cada ECG se toma como un paciente. Split 80/10/10
    estratificado por la combinación de etiquetas.

Se descartan los ECGs sin ninguna superclase diagnóstica (por ej. solo "AFIB/AFL").

Uso:  python src/make_splits.py
Sale: data/processed/splits.csv  (una fila por imagen, con columna "split")
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
SEED = 42


def _strata(combo: pd.Series, min_n: int) -> pd.Series:
    """Junta las combinaciones de etiquetas poco frecuentes para poder estratificar."""
    combo = combo.where(combo.map(combo.value_counts()) >= min_n, "rara")
    if (combo == "rara").sum() < min_n:  # si "rara" quedó con muy pocos, va con la más común
        combo = combo.replace("rara", combo.mode()[0])
    return combo


def split_d1(rec: pd.DataFrame) -> pd.Series:
    combo = rec[CLASSES].astype(str).agg("".join, axis=1)
    tr, tmp = train_test_split(rec.index, test_size=0.2, stratify=_strata(combo, 10), random_state=SEED)
    va, te = train_test_split(tmp, test_size=0.5, stratify=_strata(combo.loc[tmp], 2), random_state=SEED)
    s = pd.Series("train", index=rec.index)
    s.loc[va], s.loc[te] = "val", "test"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--ptbxl-dir", default="data/ptbxl")
    args = ap.parse_args()

    m = pd.read_csv(Path(args.processed) / "manifest.csv")
    m = m[m.has_label == 1].copy()
    rec = m.drop_duplicates("record_id").set_index("record_id")

    split = pd.Series(index=rec.index, dtype=object)

    # D0 -> folds oficiales de PTB-XL
    db = pd.read_csv(Path(args.ptbxl_dir) / "ptbxl_database.csv", index_col="ecg_id")
    d0 = rec[rec.source == "D0"]
    folds = d0.index.str.split("_").str[1].astype(int).map(db.strat_fold)
    split.loc[d0.index] = pd.Series(folds, index=d0.index).map(
        lambda f: "test" if f == 10 else ("val" if f == 9 else "train"))

    # D1 -> estratificado por combinación de etiquetas
    d1 = rec[rec.source == "D1"]
    split.loc[d1.index] = split_d1(d1)

    m["split"] = m.record_id.map(split)

    # Chequeo de fuga: ningún paciente en más de un split
    leak = m.groupby("patient_id").split.nunique()
    assert (leak == 1).all(), f"¡Fuga! pacientes en varios splits: {leak[leak > 1].index.tolist()[:5]}"

    out = Path(args.processed) / "splits.csv"
    m.to_csv(out, index=False)

    r = m.drop_duplicates("record_id")
    print("✅", out, "| sin fuga de pacientes entre splits\n")
    tab = r.groupby("split")[CLASSES].sum()
    tab.insert(0, "ECGs", r.split.value_counts())
    tab.insert(1, "imágenes", m.split.value_counts())
    print(tab.loc[["train", "val", "test"]].to_string())


if __name__ == "__main__":
    main()
