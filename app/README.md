---
title: ECG por foto · Clasificador con IA
emoji: 🫀
colorFrom: red
colorTo: blue
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
pinned: false
license: mit
short_description: Foto de un ECG de 12 derivaciones → 5 diagnósticos + Grad-CAM
---

# 🫀 Diagnóstico de ECG a partir de una foto

Subí una foto o escaneo de un **ECG de 12 derivaciones en papel**. El modelo estima la probabilidad de las 5 superclases diagnósticas de PTB-XL y muestra con **Grad-CAM** en qué zonas de la imagen se apoyó.

| Clase | Significado | AUROC en test |
|---|---|---|
| NORM | ECG normal | 0.947 |
| MI | Infarto de miocardio | 0.871 |
| STTC | Cambios del ST/T | 0.891 |
| CD | Trastornos de conducción | 0.860 |
| HYP | Hipertrofia | 0.876 |
| **Macro** | | **0.889** |

- **Modelo:** ConvNeXt-Tiny preentrenada en ImageNet-22k, con *fine-tuning* multi-etiqueta a 512 px.
- **Datos:** ECG-Image-Database (PhysioNet). Son ECGs impresos y después fotografiados, escaneados o degradados.
- **Evaluación:** 201 ECGs de test, con split por paciente y sin fuga de datos. Las métricas son por ECG: se promedian todas sus fotos.
- **Robustez:** el rendimiento es parecido en los 10 tipos de captura del dataset (AUROC por imagen entre 0,86 y 0,89).

⚠️ Proyecto educativo y de portfolio. **No es un dispositivo médico** y no debe usarse para diagnóstico.
