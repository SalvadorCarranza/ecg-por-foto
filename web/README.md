---
title: ECG por foto
emoji: 🫀
colorFrom: red
colorTo: blue
sdk: static
pinned: false
license: mit
short_description: Foto de un ECG → 5 diagnósticos con IA, en tu navegador
---

# 🫀 ECG por foto

Subí la foto de un **electrocardiograma de 12 derivaciones en papel** y una red neuronal estima la probabilidad de las 5 superclases diagnósticas de PTB-XL. Con **Grad-CAM** muestra en qué zonas de la imagen se apoyó.

**Todo corre en tu navegador** con ONNX Runtime Web (WebGPU o WebAssembly): la foto no se sube a ningún servidor.

| Clase | Significado | AUROC en test |
|---|---|---|
| NORM | ECG normal | 0,947 |
| MI | Infarto de miocardio | 0,871 |
| STTC | Cambios del ST/T | 0,891 |
| CD | Trastornos de conducción | 0,860 |
| HYP | Hipertrofia | 0,876 |
| **Promedio** | | **0,889** |

- **Modelo:** ConvNeXt-Tiny (ImageNet-22k), con *fine-tuning* multi-etiqueta a 512 px. Se exportó a ONNX con pesos en float16 (56 MB).
- **Datos:** ECG-Image-Database (PhysioNet). Son ECGs impresos y después fotografiados, escaneados o degradados.
- **Evaluación:** 201 ECGs de test, con split por paciente y sin fuga de datos. Las métricas son por ECG: se promedian todas sus fotos.
- **Grad-CAM en el navegador:** la cabeza del modelo (promedio → LayerNorm → lineal) permite calcular el gradiente de forma exacta, sin autograd.

⚠️ Proyecto educativo y de portfolio. **No es un dispositivo médico** y no debe usarse para decisiones clínicas.

Hecho por Salvador Carranza, ingeniero biomédico.
