"""
Paso 1 - Preparación de datos
=============================
Lee las imágenes de ECG de la carpeta archive/ (o directo de archive.zip),
las achica, las guarda como JPEG y arma un manifest.csv con las etiquetas.

Etiquetas (5 superclases de PTB-XL): NORM, MI, STTC, CD, HYP
  - D1: vienen en la línea "# Labels:" de cada .hea
  - D0: los IDs son ecg_id de PTB-XL -> se etiquetan con ptbxl_database.csv + scp_statements.csv
  - D2: sin etiquetas (se puede exportar igual con --folders D2 para usar de demo)

Uso:
  python src/prepare_data.py --src ../archive
  python src/prepare_data.py --src ../archive --limit 10      # prueba rápida
"""
from __future__ import annotations

import argparse
import ast
import os
import re
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps
from tqdm import tqdm

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
IMG_EXT = (".png", ".jpg", ".jpeg")

# Etiquetas de D1 (formato PhysioNet Challenge 2024) -> superclase PTB-XL.
# Las de ritmo (AFIB/AFL, BRADY, TACHY, PVC, PAC) no son superclases diagnósticas y se ignoran.
D1_MAP = {"NORM": "NORM", "CD": "CD", "STTC": "STTC", "HYP": "HYP",
          "OLD MI": "MI", "ACUTE MI": "MI", "MI": "MI"}

class Source:
    """Lee igual desde la carpeta descomprimida (archive/) o desde archive.zip."""

    def __init__(self, path: str):
        self.path = Path(path)
        self.is_zip = self.path.suffix.lower() == ".zip"
        self._z = zipfile.ZipFile(self.path) if self.is_zip else None

    def names(self) -> list[str]:
        if self.is_zip:
            return self._z.namelist()
        return [p.relative_to(self.path).as_posix() for p in self.path.rglob("*") if p.is_file()]

    def open(self, name: str):
        return self._z.open(name) if self.is_zip else open(self.path / name, "rb")

    def read_text(self, name: str) -> str:
        with self.open(name) as f:
            return f.read().decode(errors="ignore")


_src: Source | None = None


def _init_worker(src_path: str):
    global _src
    _src = Source(src_path)


def _resize_one(member: str, dst: str, max_side: int) -> tuple[str, bool, str]:
    """Abre una imagen, la achica y la guarda. Devuelve (dst, ok, error)."""
    if os.path.exists(dst):
        return dst, True, ""
    try:
        with _src.open(member) as f:
            im = Image.open(f)
            if im.format == "JPEG":
                im.draft("RGB", (max_side, max_side))  # decodifica más rápido fotos grandes
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((max_side, max_side), Image.LANCZOS)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            im.save(dst, "JPEG", quality=90, optimize=True)
        return dst, True, ""
    except Exception as e:  # imagen corrupta, etc.
        return dst, False, f"{member}: {e}"


def parse_hea_labels(text: str) -> list[str] | None:
    for line in text.splitlines():
        if line.lower().startswith("# labels"):
            raw = line.split(":", 1)[1]
            return [x.strip() for x in raw.split(",") if x.strip()]
    return None


def load_ptbxl(ptbxl_dir: Path) -> pd.DataFrame | None:
    db, scp = ptbxl_dir / "ptbxl_database.csv", ptbxl_dir / "scp_statements.csv"
    if not (db.exists() and scp.exists()):
        return None
    df = pd.read_csv(db, index_col="ecg_id")
    st = pd.read_csv(scp, index_col=0)
    st = st[st.diagnostic == 1]

    def to_super(codes: str) -> list[str]:
        d = ast.literal_eval(codes)
        return sorted({st.loc[c, "diagnostic_class"] for c in d if c in st.index})

    df["superclasses"] = df.scp_codes.apply(to_super)
    return df[["patient_id", "superclasses", "scp_codes", "strat_fold"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="carpeta archive/ descomprimida (o archive.zip)")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--ptbxl-dir", default="data/ptbxl")
    ap.add_argument("--folders", nargs="+", default=["D0", "D1"])
    ap.add_argument("--max-side", type=int, default=1024, help="lado mayor de la imagen guardada")
    ap.add_argument("--limit", type=int, default=0, help="procesar solo N registros por carpeta (prueba)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    src = Source(args.src)
    names = src.names()

    # Agrupar archivos por registro: "D1/D1_000001/D1_000001_04.jpeg" -> ("D1", "D1_000001")
    records: dict[tuple[str, str], dict] = defaultdict(lambda: {"hea": None, "imgs": []})
    for n in names:
        parts = n.split("/")
        if len(parts) != 3 or parts[0] not in args.folders:
            continue
        key = (parts[0], parts[1])
        if n.endswith(".hea"):
            records[key]["hea"] = n
        elif n.lower().endswith(IMG_EXT):
            records[key]["imgs"].append(n)

    keys = sorted(records)
    if args.limit:
        count, limited = defaultdict(int), []
        for k in keys:
            count[k[0]] += 1
            if count[k[0]] <= args.limit:
                limited.append(k)
        keys = limited

    ptbxl = load_ptbxl(Path(args.ptbxl_dir))
    if "D0" in args.folders and ptbxl is None:
        print(f"⚠️  No encontré ptbxl_database.csv / scp_statements.csv en {args.ptbxl_dir}: "
              "D0 se exporta SIN etiquetas (se pueden agregar después re-corriendo el script).")

    rows, jobs = [], []
    for folder, rec in keys:
        info = records[(folder, rec)]
        raw, supers, patient = "", None, f"{rec}"  # por defecto: cada registro es su propio "paciente"
        if folder == "D1" and info["hea"]:
            labs = parse_hea_labels(src.read_text(info["hea"])) or []
            raw = "|".join(labs)
            supers = sorted({D1_MAP[l.upper()] for l in labs if l.upper() in D1_MAP})
        elif folder == "D0" and ptbxl is not None:
            ecg_id = int(re.sub(r"\D", "", rec.split("_", 1)[1]))
            if ecg_id in ptbxl.index:
                r = ptbxl.loc[ecg_id]
                raw, supers = r.scp_codes, r.superclasses
                patient = f"PTBXL_{int(r.patient_id)}"

        for m in sorted(info["imgs"]):
            stem = Path(m).stem  # D1_000001_04
            img_type = stem[len(rec) + 1:]  # 04, 15, p00, l01...
            dst = out / "images" / folder / f"{stem}.jpg"
            jobs.append((m, str(dst)))
            row = {"image": str(dst.relative_to(out)), "record_id": rec, "source": folder,
                   "patient_id": patient, "img_type": img_type, "raw_labels": raw,
                   "has_label": int(bool(supers))}
            for c in CLASSES:
                row[c] = int(c in (supers or []))
            rows.append(row)

    print(f"Registros: {len(keys)} | Imágenes a procesar: {len(jobs)} | workers: {args.workers}")
    failed = []
    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(args.src,)) as ex:
        futs = [ex.submit(_resize_one, m, d, args.max_side) for m, d in jobs]
        for f in tqdm(as_completed(futs), total=len(futs), unit="img"):
            _, ok, err = f.result()
            if not ok:
                failed.append(err)

    df = pd.DataFrame(rows)
    bad = {str(Path(e.split(":")[0]).stem) for e in failed}
    if bad:
        df = df[~df.image.apply(lambda p: Path(p).stem in bad)]
        (out / "failed.txt").write_text("\n".join(failed))
    df.to_csv(out / "manifest.csv", index=False)

    lab = df[df.has_label == 1].drop_duplicates("record_id")
    print("\n✅ Listo:", out / "manifest.csv")
    print(f"Imágenes: {len(df)} | Registros con etiqueta: {lab.record_id.nunique()} / {df.record_id.nunique()}")
    print("ECGs por clase:", {c: int(lab[c].sum()) for c in CLASSES})
    if failed:
        print(f"⚠️  {len(failed)} imágenes fallaron (ver failed.txt)")


if __name__ == "__main__":
    main()
