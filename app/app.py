"""
Demo web: foto de un ECG de 12 derivaciones -> probabilidad de 5 superclases diagnósticas (PTB-XL)
Se despliega en Hugging Face Spaces (Gradio). Necesita en la misma carpeta:
  model.pt, config.json  (exportados por notebooks/02_entrenamiento_kaggle.ipynb)
"""
import json
from pathlib import Path

import gradio as gr
import matplotlib
import numpy as np
import timm
import torch
from PIL import Image, ImageOps

HERE = Path(__file__).parent
CFG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
CLASSES, NOMBRES, THR = CFG["classes"], CFG["nombres"], CFG["thresholds"]
SIZE = CFG["img_size"]
MEAN = torch.tensor(CFG["mean"]).view(3, 1, 1)
STD = torch.tensor(CFG["std"]).view(3, 1, 1)

DESCRIPCION_CLASE = {
    "NORM": "ECG dentro de parámetros normales",
    "MI": "Signos de infarto de miocardio (agudo o antiguo)",
    "STTC": "Alteraciones del segmento ST y/o de la onda T",
    "CD": "Trastornos de la conducción (bloqueos de rama, bloqueos AV, etc.)",
    "HYP": "Signos de hipertrofia (ventricular o auricular)",
}

torch.set_num_threads(2)
model = timm.create_model(CFG["model"], pretrained=False, num_classes=len(CLASSES))
model.load_state_dict(torch.load(HERE / "model.pt", map_location="cpu"))
model.eval()


def letterbox(im: Image.Image, size: int) -> Image.Image:
    w, h = im.size
    s = size / max(w, h)
    im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return canvas


def preprocess(im: Image.Image):
    im = ImageOps.exif_transpose(im).convert("RGB")
    im.thumbnail((640, 640), Image.LANCZOS)  # igual que en el entrenamiento (imágenes de 640 px)
    boxed = letterbox(im, SIZE)
    x = torch.from_numpy(np.asarray(boxed, dtype=np.float32) / 255.0).permute(2, 0, 1)
    return ((x - MEAN) / STD).unsqueeze(0), boxed


def gradcam(x: torch.Tensor, cls: int) -> np.ndarray:
    model.zero_grad()
    feats = model.forward_features(x)
    feats.retain_grad()
    model.forward_head(feats)[0, cls].backward()
    w = feats.grad.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * feats).sum(1))[0].detach().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return np.asarray(Image.fromarray((cam * 255).astype("uint8")).resize((SIZE, SIZE), Image.BILINEAR)) / 255.0


def overlay(base: Image.Image, cam: np.ndarray, alpha: float = 0.4) -> Image.Image:
    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    out = (1 - alpha) * np.asarray(base, dtype=np.float32) / 255.0 + alpha * heat
    return Image.fromarray((out.clip(0, 1) * 255).astype("uint8"))


def analizar(img):
    if img is None:
        raise gr.Error("Subí una foto o escaneo de un ECG de 12 derivaciones.")
    x, boxed = preprocess(img)
    with torch.no_grad():
        probs = torch.sigmoid(model(x))[0].numpy()

    etiquetas = {f"{c} · {NOMBRES[c]}": float(p) for c, p in zip(CLASSES, probs)}
    positivos = [c for c, p in zip(CLASSES, probs) if p >= THR[c]]
    top = int(np.argmax(probs))
    mapa = overlay(boxed, gradcam(x, top))

    if positivos:
        lineas = [f"- **{c} · {NOMBRES[c]}**: {DESCRIPCION_CLASE[c]} (p = {probs[CLASSES.index(c)]:.2f}, umbral {THR[c]:.2f})"
                  for c in positivos]
        resumen = "### Hallazgos que superan el umbral\n" + "\n".join(lineas)
    else:
        resumen = "### Ninguna clase supera su umbral\nEl modelo no está seguro. Probá con una foto más nítida, de frente y con buena luz."
    resumen += f"\n\nEl mapa de calor muestra en qué zonas se apoyó el modelo para **{CLASSES[top]}**."
    return etiquetas, mapa, resumen


# Ejemplos: en la carpeta examples/ o sueltos al lado de app.py (ejemplo_*.jpg)
EJEMPLOS = sorted({str(p) for p in list((HERE / "examples").glob("*.jpg")) + list(HERE.glob("ejemplo_*.jpg"))})


def tabla_metricas() -> str:
    """Arma la tabla de rendimiento en test a partir de metrics.json (exportado por src/train.py)."""
    f = HERE / "metrics.json"
    if not f.exists():
        return "_No se encontró metrics.json._"
    m = json.loads(f.read_text(encoding="utf-8"))
    filas = ["| Clase | ECGs positivos en test | AUROC | Sensibilidad | Especificidad |", "|---|---|---|---|---|"]
    for r in m["test_por_ecg"]:
        nombre = "**Promedio (macro)**" if r["clase"] == "MACRO" else f"{r['clase']} · {NOMBRES[r['clase']]}"
        n = "" if r["clase"] == "MACRO" else int(r["n_pos"])
        filas.append(f"| {nombre} | {n} | {r['AUROC']:.3f} | {r['sensibilidad']:.2f} | {r['especificidad']:.2f} |")
    rob = [r["AUROC_macro"] for r in m.get("robustez_por_tipo", [])]
    extra = (f"\n\nRinde parecido en los {len(rob)} tipos de captura del dataset (foto, escaneo, papel arrugado, etc.): "
             f"AUROC macro por imagen entre **{min(rob):.2f} y {max(rob):.2f}**.") if rob else ""
    return ("Evaluado en el **set de test**: 201 ECGs de pacientes que el modelo nunca vio durante el entrenamiento. "
            "Las probabilidades de todas las fotos de un mismo ECG se promedian.\n\n" + "\n".join(filas) + extra +
            "\n\n**Limitaciones conocidas:** NORM es la clase más fácil. CD e HYP son las más difíciles, y el modelo tiende a "
            "sumar MI cuando hay alteraciones de conducción o del ST/T.")


with gr.Blocks(title="ECG por foto · Clasificador con IA") as demo:
    gr.Markdown(
        """
# 🫀 Diagnóstico de ECG a partir de una foto
Subí una **foto o escaneo de un ECG de 12 derivaciones en papel**. Un modelo de deep learning (ConvNeXt-Tiny, transfer learning)
estima la probabilidad de 5 superclases diagnósticas de PTB-XL y muestra con **Grad-CAM** en qué zonas se apoyó.
"""
    )
    with gr.Row():
        with gr.Column(scale=1):
            entrada = gr.Image(type="pil", label="Foto del ECG", sources=["upload", "webcam", "clipboard"], height=380)
            boton = gr.Button("Analizar", variant="primary")
            if EJEMPLOS:
                gr.Examples(EJEMPLOS, inputs=entrada, label="Ejemplos del set de test (el modelo no los vio al entrenar)")
            gr.Markdown("📷 **Para una buena foto:** que entre la hoja entera, de frente, con buena luz y sin reflejos.")
        with gr.Column(scale=1):
            probs = gr.Label(num_top_classes=5, label="Probabilidad por clase")
            resumen = gr.Markdown()
            mapa = gr.Image(label="Grad-CAM: ¿dónde miró el modelo?", height=380)
    boton.click(analizar, inputs=entrada, outputs=[probs, mapa, resumen])

    with gr.Accordion("📊 ¿Qué tan bien funciona? Métricas en test", open=False):
        gr.Markdown(tabla_metricas())

    gr.Markdown(
        """
---
**⚠️ Aviso:** proyecto educativo y de portfolio. **No es un dispositivo médico** y no debe usarse para diagnóstico.
Entrenado con ECG-Image-Database (PhysioNet): imágenes generadas a partir de señales de PTB-XL y Emory, impresas y fotografiadas.
El rendimiento con impresiones reales de otros electrocardiógrafos puede ser menor.
"""
    )

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
