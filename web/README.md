---
title: ECG por foto
emoji: 🫀
colorFrom: red
colorTo: blue
sdk: static
pinned: false
license: mit
short_description: Clasificación de ECG de 12 derivaciones a partir de fotos
---

# ECG por foto

Clasificación multi-etiqueta de electrocardiogramas de 12 derivaciones a partir de fotografías de registros en papel. Una red neuronal estima la probabilidad de las cinco superclases diagnósticas de PTB-XL, y Grad-CAM señala las regiones de la imagen que más contribuyeron a cada predicción.

El análisis se ejecuta íntegramente en el navegador con ONNX Runtime Web (WebGPU o WebAssembly): la imagen no se envía a ningún servidor.

| Clase | Descripción | AUROC en test |
|---|---|---|
| NORM | ECG normal | 0,947 |
| MI | Infarto de miocardio | 0,871 |
| STTC | Alteraciones del ST/T | 0,891 |
| CD | Trastornos de la conducción | 0,860 |
| HYP | Hipertrofia | 0,876 |
| **Promedio macro** | | **0,889** |

- **Modelo:** ConvNeXt-Tiny preentrenada en ImageNet-22k, con *fine-tuning* multi-etiqueta a 512 px. Exportada a ONNX con pesos en float16 (56 MB).
- **Datos:** ECG-Image-Database (PhysioNet): electrocardiogramas impresos y luego fotografiados, escaneados o degradados.
- **Evaluación:** 201 ECGs de test con partición por paciente, sin fuga de datos. Las métricas se calculan por ECG, promediando todas sus imágenes.
- **Grad-CAM en el navegador:** la cabeza del modelo (promedio global → LayerNorm → capa lineal) permite calcular el gradiente en forma cerrada, sin diferenciación automática.

**Uso previsto:** proyecto de investigación y portfolio profesional. No es un producto médico y no debe utilizarse para el diagnóstico ni para la toma de decisiones clínicas.

Código fuente: [github.com/SalvadorCarranza/ecg-por-foto](https://github.com/SalvadorCarranza/ecg-por-foto)

Desarrollado por Salvador Carranza, Ingeniero Biomédico (Universidad Nacional de Córdoba).
