<p align="right"><strong>Español</strong> · <a href="README.en.md">English</a></p>

# ECG por foto

**Clasificación multi-etiqueta de electrocardiogramas de 12 derivaciones a partir de fotografías de registros en papel, con inferencia ejecutada íntegramente en el navegador.**

[![Demo](https://img.shields.io/badge/Demo-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://salvadorcarranza-ecg-por-foto.static.hf.space)
[![Licencia: MIT](https://img.shields.io/badge/Licencia-MIT-blue.svg)](LICENSE)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![ONNX Runtime Web](https://img.shields.io/badge/ONNX%20Runtime-Web-005CED?logo=onnx&logoColor=white)

![Mapas Grad-CAM sobre cuatro ECGs del conjunto de test](reports/gradcam.png)

<sub>Mapas Grad-CAM sobre cuatro ECGs del conjunto de test, con la clase predicha y la clase real. La activación se concentra en los trazados y no en el texto del encabezado.</sub>

> **Uso previsto.** Proyecto de investigación y de portfolio profesional. No constituye un producto médico: no cuenta con validación clínica ni con autorización regulatoria (ANMAT, FDA o marcado CE) y no debe emplearse para el diagnóstico ni para la toma de decisiones clínicas.

## Resumen

En muchos entornos clínicos el electrocardiograma se archiva y se comparte en papel, y a menudo solo se dispone de una fotografía del trazado. Este proyecto desarrolla un clasificador que recibe la imagen de un ECG de 12 derivaciones, escaneada o fotografiada, y estima la probabilidad de cinco superclases diagnósticas definidas en PTB-XL: ECG normal (NORM), infarto de miocardio (MI), alteraciones del ST/T (STTC), trastornos de la conducción (CD) e hipertrofia (HYP).

El trabajo amplía la tesis de grado del autor, que abordaba la clasificación binaria de una única patología, hacia un problema multi-etiqueta con imágenes adquiridas en condiciones reales.

**Aspectos destacados**

- Pipeline completo y reproducible: preparación de datos, partición por paciente, entrenamiento, evaluación, exportación y despliegue.
- Evaluación a nivel de ECG sobre 201 registros de pacientes no vistos durante el entrenamiento, con un AUROC macro de 0,889.
- Data augmentation específica para fotografías de papel y control de atajos de aprendizaje mediante enmascaramiento del encabezado y Grad-CAM.
- Inferencia local con ONNX Runtime Web (WebGPU o WebAssembly): la imagen no se transmite a ningún servidor.

## Demo

- **Aplicación web:** https://salvadorcarranza-ecg-por-foto.static.hf.space
- **Repositorio del Space:** https://huggingface.co/spaces/salvadorcarranza/ecg-por-foto

## Resultados

El conjunto de test está formado por 201 ECGs (1.446 imágenes) sin pacientes en común con los conjuntos de entrenamiento y validación. La probabilidad asignada a cada ECG es el promedio de las predicciones sobre todas sus imágenes. Los umbrales de decisión por clase se seleccionaron en el conjunto de validación, maximizando F1.

| Clase | Casos positivos | AUROC | Sensibilidad | Especificidad | F1 |
|---|---:|---:|---:|---:|---:|
| ECG normal (NORM) | 96 | 0,947 | 0,875 | 0,876 | 0,870 |
| Infarto de miocardio (MI) | 44 | 0,871 | 0,750 | 0,841 | 0,647 |
| Alteraciones del ST/T (STTC) | 39 | 0,891 | 0,795 | 0,840 | 0,646 |
| Trastornos de la conducción (CD) | 52 | 0,860 | 0,654 | 0,933 | 0,708 |
| Hipertrofia (HYP) | 23 | 0,876 | 0,739 | 0,848 | 0,507 |
| **Promedio macro** | | **0,889** | **0,763** | **0,868** | **0,676** |

- **Evaluación por imagen.** Sin agregar por ECG, el AUROC macro es 0,873.
- **Robustez a las condiciones de captura.** El AUROC macro por imagen se mantiene entre 0,859 y 0,893 en los 10 tipos de imagen del dataset (distorsiones digitales, escaneos, fotografías con teléfono o de pantalla, papel manchado o con moho).
- **Referencia.** Los modelos que operan sobre la señal digital de PTB-XL alcanzan un AUROC macro cercano a 0,93 en estas superclases ([Strodthoff et al., 2021](https://arxiv.org/abs/2004.13701)). La comparación no es directa, porque el conjunto de test es distinto, pero da una idea de la información que se pierde con la impresión y la captura fotográfica.

<p align="center">
  <img src="reports/roc_test.png" width="44%" alt="Curvas ROC por clase en el conjunto de test">
  <img src="reports/curvas.png" width="54%" alt="Pérdida de entrenamiento y validación, y AUROC macro de validación por época">
</p>

<p align="center"><sub>Izquierda: curvas ROC por clase en el conjunto de test. Derecha: pérdida de entrenamiento y validación, y AUROC macro de validación por época.</sub></p>

El sobreajuste aparece a partir de la época 5: la pérdida de validación aumenta mientras el AUROC se estabiliza. Se conservó el checkpoint de la época 6 (AUROC macro de validación de 0,926) y el early stopping detuvo el entrenamiento en la época 10.

## Metodología

```
imagen del ECG ─► letterbox 512 px ─► ConvNeXt-Tiny ─► 5 probabilidades ─► umbral por clase
                                            └─────────► Grad-CAM
```

### Datos

Se utilizó [ECG-Image-Database](https://arxiv.org/abs/2409.16612), que contiene imágenes de 1.977 ECGs (977 de PTB-XL y 1.000 de Emory Healthcare) generadas a partir de las señales originales: versiones con distorsiones digitales, hojas impresas escaneadas o fotografiadas con distintos teléfonos, fotografías de pantalla y papel degradado de forma deliberada (manchas, humedad, moho). Se incluyeron los 1.888 ECGs con al menos una superclase diagnóstica, que suman 13.276 imágenes.

### Etiquetas

Para los registros de PTB-XL, los códigos SCP diagnósticos se agruparon en las cinco superclases oficiales del dataset. Para los registros de Emory se emplearon las etiquetas del encabezado WFDB (`.hea`), unificando el infarto agudo y el antiguo en MI. El problema es multi-etiqueta: un mismo ECG puede pertenecer a varias superclases.

### Partición de los datos

La partición se realizó a nivel de paciente: todas las imágenes de un ECG, y todos los ECGs de un mismo paciente, pertenecen a un único conjunto. En PTB-XL se respetaron los folds oficiales (fold 9 para validación y fold 10 para test); los registros de Emory se dividieron con estratificación por combinación de etiquetas. Una verificación automática impide que un paciente aparezca en más de un conjunto.

| Conjunto | ECGs | Imágenes |
|---|---:|---:|
| Entrenamiento | 1.507 | 10.588 |
| Validación | 180 | 1.242 |
| Test | 201 | 1.446 |

### Modelo

ConvNeXt-Tiny preentrenada en ImageNet-22k y ajustada en ImageNet-1k (`convnext_tiny.fb_in22k_ft_in1k`, [timm](https://github.com/huggingface/pytorch-image-models)), con 28 millones de parámetros. Se realizó *fine-tuning* completo con una salida sigmoide por clase.

### Entrenamiento

| Parámetro | Valor |
|---|---|
| Entrada | 512 px con *letterbox* (sin deformación), normalización de ImageNet |
| Función de pérdida | Entropía cruzada binaria con `pos_weight` = √(negativos / positivos) por clase |
| Optimizador | AdamW, tasa de aprendizaje 2·10⁻⁴, *weight decay* 0,05 |
| Planificación | 1 época de *warmup* lineal y decaimiento coseno hasta 0 |
| Lote y regularización | 24 imágenes, precisión mixta (fp16), *gradient clipping* 2,0, *drop path* 0,1 |
| Detención | Hasta 12 épocas, *early stopping* con paciencia 4 sobre el AUROC macro de validación por ECG |
| Hardware | GPU NVIDIA T4 (Google Colab), alrededor de 9 minutos por época |

### Data augmentation

Las transformaciones reproducen las variaciones propias de una fotografía de papel:

- **Enmascaramiento del encabezado** (probabilidad 0,5). La hoja incluye identificador, edad, sexo, fecha y, en algunos casos, un código QR; ocultarlo evita que el modelo aprenda atajos ajenos al trazado.
- **Variaciones de captura:** rotaciones de 90° y pequeñas rotaciones (±3°), perspectiva, recompresión JPEG, cambios de brillo, contraste y color, desenfoque y escala de grises.
- **Sin espejado horizontal**, ya que invertiría el orden de las derivaciones y el sentido temporal del trazado.

### Umbrales de decisión

Para cada clase se eligió el umbral que maximiza F1 en el conjunto de validación. El conjunto de test no intervino en ninguna decisión de modelado.

### Explicabilidad

Se calcularon mapas Grad-CAM sobre la última etapa convolucional. Dado que la cabeza del modelo es promedio global → LayerNorm → capa lineal, el gradiente admite una expresión cerrada y el mapa también se calcula en el navegador, sin diferenciación automática.

### Despliegue

El modelo se exportó a ONNX (opset 17) con pesos en float16 (56 MB), con una diferencia máxima de 4,3·10⁻⁴ en las probabilidades respecto de PyTorch. La aplicación web es una página estática publicada en Hugging Face Spaces que ejecuta el modelo con ONNX Runtime Web: WebGPU cuando está disponible y WebAssembly como alternativa. En una MacBook Air con Apple Silicon, la inferencia demora entre 0,2 y 0,4 s por imagen con WebGPU.

## Limitaciones

- El conjunto de test (201 ECGs) implica una incertidumbre considerable en las métricas por clase, en particular para hipertrofia (23 casos positivos).
- Todas las imágenes provienen del mismo generador de hojas (cuatro columnas y la derivación II como tira de ritmo). El desempeño con otros formatos de impresión y otros electrocardiógrafos no fue evaluado.
- Todavía no se dispone de validación externa con datos de otra institución.
- La clase "normal" corresponde a la superclase NORM de PTB-XL y no a una revisión cardiológica independiente.

## Reproducibilidad

### Entorno

```bash
git clone https://github.com/SalvadorCarranza/ecg-por-foto.git
cd ecg-por-foto
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Datos

Los datos no se distribuyen con el repositorio.

1. Descargar [ECG-Image-Database](https://www.kaggle.com/datasets/physionet/ecg-image-database) y descomprimirlo en `../archive`.
2. Descargar `ptbxl_database.csv` y `scp_statements.csv` de [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) en `data/ptbxl/`.

### Ejecución

```bash
python src/prepare_data.py --src ../archive    # imágenes y data/processed/manifest.csv
python src/make_splits.py                      # data/processed/splits.csv
python src/train.py --per-record 0 --epochs 12 --batch-size 24   # se recomienda GPU NVIDIA
python src/export_web.py                       # web/model.onnx y web/modelo.json
python -m http.server 8000 -d web              # http://localhost:8000
```

Para entrenar en Google Colab, `python src/pack_for_colab.py` genera `data/ecg_colab.zip`. El archivo debe ubicarse en `MyDrive/ARIELCITO` y el entrenamiento se ejecuta desde `notebooks/03_entrenamiento_colab.ipynb`.

Los pesos entrenados no se incluyen por su tamaño. El modelo ONNX que utiliza la demo está disponible en el [Space de Hugging Face](https://huggingface.co/spaces/salvadorcarranza/ecg-por-foto/tree/main).

## Estructura del repositorio

```
ecg-por-foto/
├── src/
│   ├── prepare_data.py    # imágenes normalizadas a 1024 px y manifest.csv con etiquetas
│   ├── make_splits.py     # partición entrenamiento/validación/test a nivel de paciente
│   ├── train.py           # entrenamiento, evaluación, figuras y modelo para la app
│   ├── pack_for_colab.py  # paquete de datos y código para Google Colab
│   └── export_web.py      # exportación a ONNX float16 y metadatos para la web
├── notebooks/
│   ├── 01_exploracion.ipynb          # análisis exploratorio del dataset
│   └── 03_entrenamiento_colab.ipynb  # entrenamiento en Google Colab
├── reports/               # métricas y figuras del modelo final
├── web/                   # aplicación web estática (Hugging Face Spaces)
├── app/                   # interfaz alternativa con Gradio para uso local
└── requirements.txt
```

## Trabajo futuro

- Estimación de la frecuencia cardíaca y detección de fibrilación o aleteo auricular y de extrasístoles.
- Entrenamiento con imágenes sintéticas generadas con ECG-Image-Kit a partir de los ~17.000 ECGs de entrenamiento de PTB-XL, con diversidad de formatos de hoja.
- Comparación de arquitecturas y de resolución de entrada (512 frente a 768 px).
- Validación externa con imágenes de otras fuentes.

## Referencias

- Reyna, M. A., et al. (2024). *ECG-Image-Database: A dataset of ECG images with real-world imaging and scanning artifacts; a foundation for computerized ECG image digitization and analysis.* [arXiv:2409.16612](https://arxiv.org/abs/2409.16612).
- Wagner, P., et al. (2020). *PTB-XL, a large publicly available electrocardiography dataset.* Scientific Data, 7, 154. [PhysioNet](https://physionet.org/content/ptb-xl/1.0.3/).
- Shivashankara, K. K., et al. (2024). *ECG-Image-Kit: A synthetic image generation toolbox to facilitate deep learning-based electrocardiogram digitization.* Physiological Measurement, 45(5), 055019. [doi:10.1088/1361-6579/ad4954](https://doi.org/10.1088/1361-6579/ad4954).
- Strodthoff, N., et al. (2021). *Deep learning for ECG analysis: Benchmarks and insights from PTB-XL.* IEEE Journal of Biomedical and Health Informatics, 25(5), 1519–1528. [arXiv:2004.13701](https://arxiv.org/abs/2004.13701).
- Liu, Z., et al. (2022). *A ConvNet for the 2020s.* CVPR. [arXiv:2201.03545](https://arxiv.org/abs/2201.03545).
- Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual explanations from deep networks via gradient-based localization.* ICCV. [arXiv:1610.02391](https://arxiv.org/abs/1610.02391).

## Licencia

El código se distribuye bajo licencia MIT (ver [LICENSE](LICENSE)). Los datos y las imágenes de ejemplo provienen de los datasets citados y conservan sus licencias originales. La tipografía Archivo (Omnibus-Type) se distribuye bajo la SIL Open Font License.

## Autor

**Salvador Carranza**, Ingeniero Biomédico (Universidad Nacional de Córdoba).
