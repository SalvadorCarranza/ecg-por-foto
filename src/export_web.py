"""
Paso 5 - Exportar el modelo para la página web (corre 100 % en el navegador)
============================================================================
Convierte app/model.pt a ONNX con dos salidas:
  - logits   [1, 5]           -> probabilidades de NORM, MI, STTC, CD, HYP
  - features [1, 768, 16, 16] -> mapa de features, para calcular Grad-CAM en JavaScript

Después guarda los pesos grandes en float16 (con un nodo Cast a float32), así el archivo pesa
la mitad (~56 MB) y el cálculo sigue en float32. Verifica que ONNX dé lo mismo que PyTorch.

También escribe web/modelo.json con clases, umbrales, normalización, parámetros de la cabeza
(LayerNorm + lineal, para el Grad-CAM analítico) y las métricas de test.

Uso (con el .venv activado):
    pip install onnx onnxruntime
    python src/export_web.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import timm
import torch
import torch.nn as nn
from onnx import TensorProto, helper, numpy_helper
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
APP, WEB = ROOT / "app", ROOT / "web"


class ConFeatures(nn.Module):
    """Devuelve logits y el mapa de features de la última etapa."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        f = self.m.forward_features(x)
        return self.m.forward_head(f), f


def pesos_a_fp16(src: Path, dst: Path) -> int:
    m = onnx.load(str(src))
    g = m.graph
    nuevos, casts = [], []
    for init in g.initializer:
        arr = numpy_helper.to_array(init)
        if arr.dtype == np.float32 and arr.size >= 1024:
            nombre16 = init.name + "__fp16"
            nuevos.append(numpy_helper.from_array(arr.astype(np.float16), nombre16))
            casts.append(helper.make_node("Cast", [nombre16], [init.name], to=TensorProto.FLOAT, name=init.name + "__cast"))
        else:
            nuevos.append(init)
    del g.initializer[:]
    g.initializer.extend(nuevos)
    nodos = list(g.node)
    del g.node[:]
    g.node.extend(casts + nodos)
    onnx.checker.check_model(m)
    onnx.save(m, str(dst))
    return len(casts)


def preprocesar(path: Path, size: int, max_side: int, mean, std) -> np.ndarray:
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    im.thumbnail((max_side, max_side), Image.LANCZOS)
    s = size / max(im.size)
    im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    x = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return ((x - np.array(mean)[:, None, None]) / np.array(std)[:, None, None])[None].astype(np.float32)


def main():
    cfg = json.loads((APP / "config.json").read_text(encoding="utf-8"))
    met = json.loads((APP / "metrics.json").read_text(encoding="utf-8"))
    WEB.mkdir(exist_ok=True)

    model = timm.create_model(cfg["model"], pretrained=False, num_classes=len(cfg["classes"]))
    model.load_state_dict(torch.load(APP / "model.pt", map_location="cpu"))
    model.eval()
    S = cfg["img_size"]

    tmp = WEB / "model_fp32.onnx"
    torch.onnx.export(ConFeatures(model).eval(), (torch.randn(1, 3, S, S),), str(tmp),
                      input_names=["input"], output_names=["logits", "features"], opset_version=17, dynamo=False)
    n = pesos_a_fp16(tmp, WEB / "model.onnx")
    tmp.unlink()
    print(f"✅ web/model.onnx ({(WEB / 'model.onnx').stat().st_size / 1e6:.1f} MB, {n} tensores en float16)")

    # Verificación contra PyTorch con los ejemplos de la app
    sess = ort.InferenceSession(str(WEB / "model.onnx"), providers=["CPUExecutionProvider"])
    ejemplos = sorted((APP / "examples").glob("*.jpg"))
    for f in ejemplos:
        x = preprocesar(f, S, 640, cfg["mean"], cfg["std"])
        with torch.no_grad():
            p_pt = torch.sigmoid(model(torch.from_numpy(x)))[0].numpy()
        p_onnx = 1 / (1 + np.exp(-sess.run(["logits"], {"input": x})[0][0]))
        print(f"   {f.name:28s} máx |Δp| PyTorch vs ONNX = {np.abs(p_pt - p_onnx).max():.1e}")

    h = model.head  # NormMlpClassifierHead: global_pool -> norm (LayerNorm2d) -> flatten -> fc
    r6 = lambda v: [float(f"{x:.6g}") for x in np.asarray(v).ravel()]
    rob = [r["AUROC_macro"] for r in met["robustez_por_tipo"]]
    limpio = lambda v: None if isinstance(v, float) and math.isnan(v) else (round(v, 4) if isinstance(v, float) else v)
    modelo = {
        "version": "v1",
        "arquitectura": cfg["model"],
        "img_size": S, "prep_max_side": 640,
        "classes": cfg["classes"],
        "thresholds": {k: round(v, 4) for k, v in cfg["thresholds"].items()},
        "mean": cfg["mean"], "std": cfg["std"],
        "head": {"ln_weight": r6(h.norm.weight.detach()), "ln_bias": r6(h.norm.bias.detach()), "ln_eps": float(h.norm.eps),
                 "fc_weight": [r6(row) for row in h.fc.weight.detach().numpy()], "fc_bias": r6(h.fc.bias.detach())},
        "metricas": {"test_por_ecg": [{k: limpio(v) for k, v in r.items()} for r in met["test_por_ecg"]],
                     "n_ecg_test": 201, "n_ecg_train": 1507,
                     "auroc_macro_por_imagen": round(met["test_auroc_macro_por_imagen"], 4),
                     "robustez_min": round(min(rob), 3), "robustez_max": round(max(rob), 3), "n_tipos_captura": len(rob)},
    }
    (WEB / "modelo.json").write_text(json.dumps(modelo, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print("✅ web/modelo.json")


if __name__ == "__main__":
    sys.exit(main())
