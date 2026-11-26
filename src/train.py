"""
Paso 3 - Entrenamiento local (Mac con Apple Silicon / GPU NVIDIA / CPU)
======================================================================
Transfer learning con ConvNeXt-Tiny (ImageNet-22k) para clasificación multi-etiqueta
de 5 superclases de PTB-XL: NORM, MI, STTC, CD, HYP.

Lee las imágenes ya procesadas (data/processed/images + splits.csv), entrena, evalúa en test,
genera figuras y exporta el modelo directamente a app/ para la demo web.

Uso local (desde la carpeta ecg-classifier, con el .venv activado):
    caffeinate -dims python src/train.py         # entrenar + evaluar (caffeinate evita que la Mac se duerma)
    caffeinate -dims python src/train.py --resume  # si se cortó, sigue desde la última época
    python src/train.py --eval-only              # solo evaluar el mejor modelo guardado

Uso en Google Colab: ver notebooks/03_entrenamiento_colab.ipynb (usa --out para guardar en Google Drive).
En GPU NVIDIA usa precisión mixta (AMP) y channels_last automáticamente.

Salidas (dentro de --out, por defecto la carpeta del proyecto):
    runs/checkpoint.pt, runs/best.pt   (pesos durante el entrenamiento)
    reports/   métricas y figuras para el README
    app/model.pt, app/config.json      (lo que usa la demo de Hugging Face)
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image, ImageDraw, ImageOps
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
NOMBRES = {"NORM": "Normal", "MI": "Infarto", "STTC": "Cambios ST/T", "CD": "Conducción", "HYP": "Hipertrofia"}
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------------- datos
def letterbox(im: Image.Image, size: int, fill=(255, 255, 255)) -> Image.Image:
    """Lleva la imagen a un cuadrado sin deformar el trazado (rellena con blanco)."""
    w, h = im.size
    s = size / max(w, h)
    im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), fill)
    canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return canvas


class PhotoAug:
    """Augmentations que imitan fotos reales de un ECG en papel."""

    def __call__(self, im: Image.Image) -> Image.Image:
        w, h = im.size
        if random.random() < 0.5:   # tapar el encabezado (ID, edad, sexo, QR) -> evita atajos
            band = int(h * random.uniform(0.08, 0.16))
            ImageDraw.Draw(im).rectangle([0, 0, w, band], fill=(255, 255, 255))
        if random.random() < 0.25:  # ~9 % del dataset viene rotado 90°
            im = im.rotate(random.choice([90, 270]), expand=True)
        if random.random() < 0.5:   # foto levemente torcida
            im = im.rotate(random.uniform(-3, 3), expand=True, fillcolor=(255, 255, 255))
        if random.random() < 0.3:   # recompresión JPEG (WhatsApp, etc.)
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=random.randint(30, 90))
            buf.seek(0)
            im = Image.open(buf).convert("RGB")
        return im


class Letterbox:
    def __init__(self, size: int):
        self.size = size

    def __call__(self, im):
        return letterbox(im, self.size)


def build_transforms(size: int):
    train = T.Compose([
        PhotoAug(), Letterbox(size),
        T.RandomApply([T.RandomPerspective(0.15, p=1.0, fill=255)], p=0.3),
        T.ColorJitter(0.3, 0.3, 0.3, 0.03),
        T.RandomApply([T.GaussianBlur(5, (0.1, 1.2))], p=0.2),
        T.RandomGrayscale(0.1),
        T.ToTensor(), T.Normalize(MEAN, STD),
    ])
    evalt = T.Compose([Letterbox(size), T.ToTensor(), T.Normalize(MEAN, STD)])
    return train, evalt


class ECGDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, data_dir: Path, tfm):
        self.paths = [str(data_dir / p) for p in frame.image]
        self.y = frame[CLASSES].values.astype("float32")
        self.tfm = tfm

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = ImageOps.exif_transpose(Image.open(self.paths[i])).convert("RGB")
        return self.tfm(im), torch.from_numpy(self.y[i])


def sample_epoch(tr_df: pd.DataFrame, per_record: int, seed: int) -> pd.DataFrame:
    """Cada época usa hasta N imágenes al azar de cada ECG: épocas más cortas,
    pero a lo largo del entrenamiento el modelo ve todas las versiones de cada ECG."""
    if per_record <= 0:
        return tr_df
    shuffled = tr_df.sample(frac=1.0, random_state=seed)
    return shuffled.groupby("record_id").head(per_record).reset_index(drop=True)


# ----------------------------------------------------------------------------- utilidades
def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def seed_all(s: int):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def amp_ctx(device: str):
    """Precisión mixta (float16) solo en GPU NVIDIA: ~2-3x más rápido en una T4."""
    if device == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def to_device(x: torch.Tensor, device: str) -> torch.Tensor:
    if device == "cuda":
        return x.to(device, non_blocking=True, memory_format=torch.channels_last)
    return x.to(device)


@torch.no_grad()
def predict(model, dl, device) -> np.ndarray:
    model.eval()
    out = []
    for x, _ in tqdm(dl, desc="prediciendo", leave=False):
        with amp_ctx(device):
            out.append(torch.sigmoid(model(to_device(x, device)).float()).cpu())
    return torch.cat(out).numpy()


def by_record(frame: pd.DataFrame, probs: np.ndarray):
    """Promedia las probabilidades de todas las imágenes de un mismo ECG."""
    p = pd.DataFrame(probs, columns=CLASSES)
    p["record_id"] = frame.record_id.values
    p = p.groupby("record_id").mean()
    y = frame.drop_duplicates("record_id").set_index("record_id").loc[p.index, CLASSES]
    return y.values, p.values


def auroc(y: np.ndarray, p: np.ndarray):
    per = {}
    for i, c in enumerate(CLASSES):
        per[c] = roc_auc_score(y[:, i], p[:, i]) if 0 < y[:, i].sum() < len(y) else float("nan")
    vals = [v for v in per.values() if not math.isnan(v)]
    return (float(np.mean(vals)) if vals else float("nan")), per


def style(ax):
    ax.grid(color="#e6e5df")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--out", default=str(ROOT), help="carpeta donde guardar runs/, reports/ y app/")
    ap.add_argument("--model", default="convnext_tiny.fb_in22k_ft_in1k")
    ap.add_argument("--img-size", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--per-record", type=int, default=3, help="imágenes por ECG en cada época (0 = todas)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--debug", action="store_true", help="prueba rápida con pocos datos y un modelo chico")
    args = ap.parse_args()

    if args.debug:
        args.model, args.img_size, args.batch_size, args.epochs = "resnet18", 128, 8, 2
        args.workers, args.no_pretrained = 0, True

    seed_all(42)
    device = pick_device()
    data_dir = Path(args.data)
    out = Path(args.out)
    runs, reports, app_dir = out / "runs", out / "reports", out / "app"
    for d in (runs, reports, app_dir):
        d.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_dir / "splits.csv")
    df = df[df.image.apply(lambda p: (data_dir / p).exists())].reset_index(drop=True)
    if args.debug:
        keep = df.drop_duplicates("record_id").groupby("split").head(3).record_id
        df = df[df.record_id.isin(keep)].reset_index(drop=True)
    tr_df, va_df, te_df = (df[df.split == s].reset_index(drop=True) for s in ["train", "val", "test"])
    print(f"Dispositivo: {device} | train {tr_df.record_id.nunique()} ECGs / {len(tr_df)} imgs | "
          f"val {va_df.record_id.nunique()} | test {te_df.record_id.nunique()}")

    tfm_train, tfm_eval = build_transforms(args.img_size)
    pin = device == "cuda"
    mk = dict(num_workers=args.workers, pin_memory=pin, persistent_workers=args.workers > 0)
    dl_va = DataLoader(ECGDataset(va_df, data_dir, tfm_eval), args.batch_size * 2, **mk)
    dl_te = DataLoader(ECGDataset(te_df, data_dir, tfm_eval), args.batch_size * 2, **mk)

    model = timm.create_model(args.model, pretrained=not args.no_pretrained, num_classes=len(CLASSES),
                              drop_path_rate=0.1 if "convnext" in args.model else 0.0)
    if device != "cuda" and hasattr(model, "set_grad_checkpointing"):
        model.set_grad_checkpointing(True)  # menos memoria (clave en una MacBook Air)
    if device == "cuda":
        model.to(device, memory_format=torch.channels_last)
    else:
        model.to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    # ------------------------------------------------------------------ entrenamiento
    if not args.eval_only:
        pos = tr_df.drop_duplicates("record_id")[CLASSES].mean().values
        pos_weight = torch.tensor(np.sqrt((1 - pos) / np.clip(pos, 1e-3, None)), dtype=torch.float32, device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        steps_per_epoch = len(sample_epoch(tr_df, args.per_record, 0)) // args.batch_size
        total, warmup = args.epochs * steps_per_epoch, steps_per_epoch

        def lr_lambda(step):
            if step < warmup:
                return (step + 1) / warmup
            return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        start, best, bad, history = 0, -1.0, 0, []
        ckpt_path = runs / "checkpoint.pt"
        if args.resume and ckpt_path.exists():
            ck = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"])
            scheduler.load_state_dict(ck["scheduler"])
            if "scaler" in ck:
                scaler.load_state_dict(ck["scaler"])
            start, best, bad, history = ck["epoch"], ck["best"], ck["bad"], ck["history"]
            print(f"↻ Reanudando desde la época {start + 1} (mejor AUROC val hasta ahora: {best:.4f})")

        for epoch in range(start, args.epochs):
            ep_df = sample_epoch(tr_df, args.per_record, seed=epoch)
            dl_tr = DataLoader(ECGDataset(ep_df, data_dir, tfm_train), args.batch_size, shuffle=True,
                               drop_last=True, num_workers=args.workers, pin_memory=pin)
            model.train(); t0 = time.time(); losses = []
            bar = tqdm(dl_tr, desc=f"época {epoch + 1}/{args.epochs}")
            for x, y in bar:
                x, y = to_device(x, device), y.to(device)
                with amp_ctx(device):
                    loss = criterion(model(x).float(), y)
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer); scaler.update(); scheduler.step()
                losses.append(loss.item())
                bar.set_postfix(loss=f"{np.mean(losses[-50:]):.4f}")

            pv = predict(model, dl_va, device)
            va_loss = float(nn.functional.binary_cross_entropy(torch.tensor(pv), torch.tensor(va_df[CLASSES].values, dtype=torch.float32)))
            macro, per = auroc(*by_record(va_df, pv))
            history.append(dict(epoch=epoch + 1, train_loss=float(np.mean(losses)), val_loss=va_loss, val_auroc=macro,
                                **{f"auc_{c}": v for c, v in per.items()}, segundos=round(time.time() - t0)))
            flag = ""
            if macro > best:
                best, bad, flag = macro, 0, "  ⭐ mejor"
                torch.save(model.state_dict(), runs / "best.pt")
            else:
                bad += 1
            print(f"época {epoch + 1:2d} | train loss {np.mean(losses):.4f} | val loss {va_loss:.4f} | "
                  f"val AUROC {macro:.4f} | {(time.time() - t0) / 60:.1f} min{flag}")
            tmp = ckpt_path.with_suffix(".tmp")  # escribir y renombrar: si se corta a mitad, el checkpoint anterior queda sano
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                            scaler=scaler.state_dict(), epoch=epoch + 1, best=best, bad=bad, history=history), tmp)
            tmp.replace(ckpt_path)
            pd.DataFrame(history).to_csv(reports / "history.csv", index=False)
            if bad >= args.patience:
                print("Early stopping: no mejora hace", args.patience, "épocas")
                break

        hist = pd.DataFrame(history)
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.8))
        a1.plot(hist.epoch, hist.train_loss, color=PALETTE[0], lw=2, marker="o", label="train")
        a1.plot(hist.epoch, hist.val_loss, color=PALETTE[1], lw=2, marker="o", label="val")
        a1.set_title("Pérdida", loc="left", fontweight="bold"); a1.set_xlabel("época"); a1.legend(frameon=False)
        a2.plot(hist.epoch, hist.val_auroc, color=PALETTE[0], lw=2, marker="o")
        a2.set_title("AUROC macro en val (por ECG)", loc="left", fontweight="bold"); a2.set_xlabel("época")
        style(a1); style(a2)
        plt.tight_layout(); plt.savefig(reports / "curvas.png", dpi=150, bbox_inches="tight"); plt.close()

    # ------------------------------------------------------------------ evaluación
    model.load_state_dict(torch.load(runs / "best.pt", map_location=device))
    if hasattr(model, "set_grad_checkpointing"):
        model.set_grad_checkpointing(False)

    # Umbral por clase elegido en VALIDACIÓN (maximiza F1). El test no se toca para esto.
    yv, pv = by_record(va_df, predict(model, dl_va, device))
    val_macro, _ = auroc(yv, pv)
    grid = np.linspace(0.05, 0.95, 91)
    thr = {c: float(grid[int(np.argmax([f1_score(yv[:, i], pv[:, i] >= t, zero_division=0) for t in grid]))])
           for i, c in enumerate(CLASSES)}

    pt_img = predict(model, dl_te, device)
    yt, pt = by_record(te_df, pt_img)
    rows = []
    for i, c in enumerate(CLASSES):
        pred, y = pt[:, i] >= thr[c], yt[:, i].astype(bool)
        tp, fn, tn, fp = (pred & y).sum(), (~pred & y).sum(), (~pred & ~y).sum(), (pred & ~y).sum()
        auc = roc_auc_score(y, pt[:, i]) if 0 < y.sum() < len(y) else float("nan")
        rows.append(dict(clase=c, n_pos=int(y.sum()), AUROC=auc, F1=f1_score(y, pred, zero_division=0),
                         sensibilidad=tp / max(1, tp + fn), especificidad=tn / max(1, tn + fp), umbral=thr[c]))
    res = pd.DataFrame(rows).set_index("clase")
    res.loc["MACRO"] = [res.n_pos.sum(), res.AUROC.mean(), res.F1.mean(), res.sensibilidad.mean(),
                        res.especificidad.mean(), float("nan")]
    img_macro, _ = auroc(te_df[CLASSES].values, pt_img)

    te_df = te_df.assign(_i=range(len(te_df)))
    rob = pd.DataFrame([dict(tipo=str(t), imagenes=len(g), AUROC_macro=auroc(g[CLASSES].values, pt_img[g._i.values])[0])
                        for t, g in te_df.groupby("img_type")]).sort_values("AUROC_macro")

    print("\n================  RESULTADOS EN TEST (por ECG)  ================")
    print(res.round(3).to_string())
    print(f"\nAUROC macro por ECG: {res.loc['MACRO', 'AUROC']:.3f} | por imagen individual: {img_macro:.3f} | val: {val_macro:.3f}")
    print("\nRobustez por tipo de captura (AUROC macro por imagen):")
    print(rob.round(3).to_string(index=False))

    # Curvas ROC
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for i, c in enumerate(CLASSES):
        if 0 < yt[:, i].sum() < len(yt):
            fpr, tpr, _ = roc_curve(yt[:, i], pt[:, i])
            ax.plot(fpr, tpr, color=PALETTE[i], lw=2, label=f"{c} · AUC {res.loc[c, 'AUROC']:.3f}")
    ax.plot([0, 1], [0, 1], color="#c3c2b7", lw=1, ls="--")
    ax.set_xlabel("1 − especificidad"); ax.set_ylabel("sensibilidad")
    ax.set_title("Curvas ROC en test (por ECG)", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="lower right"); style(ax)
    plt.tight_layout(); plt.savefig(reports / "roc_test.png", dpi=150, bbox_inches="tight"); plt.close()

    # Grad-CAM sobre 4 ECGs de test
    def gradcam(x, cls):
        model.zero_grad()
        feats = model.forward_features(x)
        feats.retain_grad()
        model.forward_head(feats)[0, cls].backward()
        w = feats.grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * feats).sum(1))[0].detach().float().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return np.asarray(Image.fromarray((cam * 255).astype("uint8")).resize((args.img_size,) * 2, Image.BILINEAR)) / 255.0

    model.eval()
    ej = te_df.drop_duplicates("record_id").sample(min(4, te_df.record_id.nunique()), random_state=1)
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    for ax in axes:
        ax.axis("off")
    for ax, (_, r) in zip(axes, ej.iterrows()):
        im = ImageOps.exif_transpose(Image.open(data_dir / r.image)).convert("RGB")
        x = tfm_eval(im).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = torch.sigmoid(model(x)).float()[0].cpu().numpy()
        c = int(np.argmax(probs))
        ax.imshow(letterbox(im, args.img_size)); ax.imshow(gradcam(x, c), cmap="jet", alpha=0.35)
        real = ", ".join(k for k in CLASSES if r[k]) or "-"
        ax.set_title(f"pred: {CLASSES[c]} ({probs[c]:.2f})  ·  real: {real}", fontsize=10)
    plt.suptitle("Grad-CAM en ECGs de test", x=0.01, ha="left", fontweight="bold"); plt.tight_layout()
    plt.savefig(reports / "gradcam.png", dpi=130, bbox_inches="tight"); plt.close()

    # Exportar para la app y el README
    model_cpu = model.to("cpu")
    torch.save(model_cpu.state_dict(), app_dir / "model.pt")
    config = dict(model=args.model, img_size=args.img_size, classes=CLASSES, nombres=NOMBRES, thresholds=thr,
                  mean=MEAN, std=STD)
    (app_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    metrics = dict(test_por_ecg=res.round(4).reset_index().to_dict("records"),
                   test_auroc_macro_por_imagen=round(img_macro, 4), val_auroc_macro=round(val_macro, 4),
                   robustez_por_tipo=rob.round(4).to_dict("records"), args=vars(args), dispositivo=device)
    (reports / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    res.round(3).to_csv(reports / "test_metrics.csv")
    print(f"\n✅ Listo. Modelo exportado a {app_dir}/ y figuras en {reports}/")


if __name__ == "__main__":
    main()
