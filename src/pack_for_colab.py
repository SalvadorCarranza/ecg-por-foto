"""
Empaqueta en un solo zip todo lo necesario para entrenar en Google Colab:
    ecg-classifier/src/train.py
    ecg-classifier/data/processed/splits.csv
    ecg-classifier/data/processed/images/...   (achicadas a 640 px de lado mayor)

El entrenamiento usa 512 px, así que 640 alcanza y el zip pesa ~1/3 que las imágenes de 1024 px.

Uso:  python src/pack_for_colab.py            -> data/ecg_colab.zip
      python src/pack_for_colab.py --max-seconds 150   (se puede cortar y re-ejecutar: sigue donde quedó)
"""
from __future__ import annotations

import argparse
import os
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


def shrink(job) -> bool:
    src, dst, side = job
    if os.path.exists(dst):
        return True
    try:
        im = Image.open(src)
        im.draft("RGB", (side, side))
        im = im.convert("RGB")
        im.thumbnail((side, side), Image.LANCZOS)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + ".part"
        im.save(tmp, "JPEG", quality=90)
        os.replace(tmp, dst)  # nunca queda una imagen a medio escribir
        return True
    except Exception as e:
        print("falló", src, e)
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", type=int, default=640)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--max-seconds", type=float, default=0, help="cortar después de N segundos (re-ejecutar para seguir)")
    args = ap.parse_args()

    proc = ROOT / "data" / "processed"
    stage = ROOT / "data" / f"colab{args.side}"
    df = pd.read_csv(proc / "splits.csv")
    jobs = [(str(proc / p), str(stage / p), args.side) for p in df.image]
    todo = [j for j in jobs if not os.path.exists(j[1])]
    print(f"{len(jobs)} imágenes | faltan achicar {len(todo)}")

    t0, step = time.time(), 256
    with ProcessPoolExecutor(args.workers) as ex:
        for i in range(0, len(todo), step):
            list(ex.map(shrink, todo[i:i + step], chunksize=8))
            if args.max_seconds and time.time() - t0 > args.max_seconds:
                print(f"⏸  corte por tiempo: faltan {max(0, len(todo) - i - step)} (volvé a correr el script)")
                return

    out = ROOT / "data" / "ecg_colab.zip"
    tmp = out.with_suffix(".zip.part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:  # sin comprimir: los JPEG ya están comprimidos
        z.write(ROOT / "src" / "train.py", "ecg-classifier/src/train.py")
        z.write(proc / "splits.csv", "ecg-classifier/data/processed/splits.csv")
        for p in df.image:
            z.write(stage / p, f"ecg-classifier/data/processed/{p}")
    os.replace(tmp, out)
    print(f"✅ {out}  ({out.stat().st_size / 1e9:.2f} GB, {len(df)} imágenes)")


if __name__ == "__main__":
    main()
