# 🫀 ECG por foto

Una red neuronal que mira la **foto de un electrocardiograma de 12 derivaciones impreso en papel** y estima la probabilidad de 5 grupos diagnósticos: ECG normal, infarto, cambios del ST/T, trastornos de conducción e hipertrofia. Con Grad-CAM muestra en qué partes del trazado se apoyó.

**[Probar la demo](https://salvadorcarranza-ecg-por-foto.static.hf.space)**: corre entera en el navegador y la foto no se sube a ningún servidor ([Space en Hugging Face](https://huggingface.co/spaces/salvadorcarranza/ecg-por-foto)).

![Grad-CAM sobre cuatro ECGs de test: el mapa de calor cae sobre los trazados y no sobre el texto del encabezado](reports/gradcam.png)

**Resultado principal:** AUROC macro de **0,889** en 201 ECGs de test que el modelo nunca vio, separados por paciente.

> ⚠️ Proyecto educativo y de portfolio. **No es un producto médico:** no tiene validación clínica ni aprobación regulatoria, y no debe usarse para tomar decisiones sobre pacientes.

## Resultados

Cada ECG del test tiene varias fotos (distintos escaneos, celulares y degradaciones). La probabilidad de cada ECG es el promedio de todas sus fotos. Los umbrales de decisión se eligieron en validación (el que da mayor F1 en cada clase), nunca en test.

| Clase | Positivos en test | AUROC | Sensibilidad | Especificidad | F1 |
|---|---:|---:|---:|---:|---:|
| Normal (NORM) | 96 | 0,947 | 0,875 | 0,876 | 0,870 |
| Infarto (MI) | 44 | 0,871 | 0,750 | 0,841 | 0,647 |
| Cambios ST/T (STTC) | 39 | 0,891 | 0,795 | 0,840 | 0,646 |
| Conducción (CD) | 52 | 0,860 | 0,654 | 0,933 | 0,708 |
| Hipertrofia (HYP) | 23 | 0,876 | 0,739 | 0,848 | 0,507 |
| **Promedio (macro)** | | **0,889** | **0,763** | **0,868** | **0,676** |

- **Foto por foto**, sin promediar por ECG, el AUROC macro es 0,873.
- **Robustez:** en los 10 tipos de imagen del dataset (distorsiones digitales, escaneos, fotos con celular o de una pantalla, papel manchado o con moho), el AUROC macro por foto va de 0,859 a 0,893.
- **Referencia:** los modelos que leen la señal digital de PTB-XL llegan a un AUROC macro de alrededor de 0,93 en estas mismas 5 superclases ([Strodthoff et al., 2021](https://arxiv.org/abs/2004.13701)). No es una comparación directa, porque el test es otro, pero da una idea de cuánto se pierde al pasar por el papel y la cámara.

<p align="center">
  <img src="reports/roc_test.png" width="44%" alt="Curvas ROC por clase en test">
  <img src="reports/curvas.png" width="54%" alt="Pérdida de entrenamiento y validación, y AUROC macro de validación por época">
</p>

El modelo empieza a sobreajustar después de la época 5: la pérdida de validación sube aunque el AUROC se mantiene. Por eso se guarda el mejor punto (época 6, AUROC de validación 0,926) y el *early stopping* cortó el entrenamiento en la época 10.

## Cómo funciona

```
foto del ECG ─► letterbox a 512 px ─► ConvNeXt-Tiny ─► 5 probabilidades ─► umbral por clase
                                            └─────────► Grad-CAM (dónde miró)
```

1. **Datos.** [ECG-Image-Database](https://arxiv.org/abs/2409.16612): 1.977 ECGs (977 de PTB-XL y 1.000 de Emory Healthcare) convertidos en hojas de ECG. Hay versiones con distorsiones digitales, hojas impresas que se escanearon o se fotografiaron con celulares, fotos de una pantalla y papel degradado a propósito (manchas, humedad, moho). Uso los 1.888 ECGs que tienen al menos una de las 5 superclases: 13.276 imágenes.
2. **Etiquetas.** En los ECGs de PTB-XL, los códigos SCP diagnósticos se agrupan en las 5 superclases oficiales del dataset. En los de Emory se usan las etiquetas de su archivo `.hea` (infarto agudo y antiguo pasan a MI). Es un problema multi-etiqueta: un ECG puede tener varias clases a la vez.
3. **Split sin fuga de datos.** Todas las fotos de un mismo ECG, y todos los ECGs de un mismo paciente, quedan del mismo lado. PTB-XL usa sus folds oficiales (9 para validación y 10 para test). Emory se divide estratificando por combinación de etiquetas. Un `assert` verifica que ningún paciente quede repartido.

   | Split | ECGs | Fotos |
   |---|---:|---:|
   | Entrenamiento | 1.507 | 10.588 |
   | Validación | 180 | 1.242 |
   | Test | 201 | 1.446 |

4. **Modelo.** ConvNeXt-Tiny preentrenada en ImageNet-22k ([timm](https://github.com/huggingface/pytorch-image-models), `convnext_tiny.fb_in22k_ft_in1k`), 28M de parámetros, con *fine-tuning* completo y una salida sigmoide por clase.
5. **Entrenamiento.** Ver la tabla de abajo. Cada época recorre las 10.588 fotos y tarda unos 9 minutos en una GPU T4 de Google Colab.
6. **Para la web.** El modelo se exporta a ONNX con los pesos en float16 (56 MB) y corre en el navegador con ONNX Runtime Web: WebGPU si hay, y si no WebAssembly. Grad-CAM también se calcula en el navegador. Como la cabeza del modelo es promedio → LayerNorm → lineal, el gradiente tiene fórmula cerrada y no hace falta autograd.

### Hiperparámetros

| | |
|---|---|
| Entrada | 512 px con *letterbox* (sin deformar la hoja), normalización de ImageNet |
| Pérdida | BCE con `pos_weight` = √(negativos / positivos) en cada clase |
| Optimizador | AdamW, lr 2·10⁻⁴, *weight decay* 0,05 |
| Learning rate | 1 época de *warmup* lineal y después coseno hasta 0 |
| Batch | 24, precisión mixta (fp16), *gradient clipping* 2,0, *drop path* 0,1 |
| Épocas | Hasta 12, con *early stopping* (paciencia 4) sobre el AUROC macro de validación por ECG |

### Data augmentation pensada para fotos de papel

- **Tapar el encabezado** (la mitad de las veces). La hoja tiene ID, edad, sexo, fecha y a veces un código QR. Sin esto, el modelo podría aprender atajos que no están en el trazado.
- **Lo que le pasa a una foto real:** rotaciones de 90° y pequeñas (±3°), perspectiva, recompresión JPEG, cambios de brillo, contraste y color, desenfoque y escala de grises.
- **Sin espejado horizontal:** invertiría el orden de las derivaciones y la dirección del tiempo.

## Limitaciones

- **201 ECGs de test** dan métricas con bastante incertidumbre, sobre todo en Hipertrofia (23 positivos).
- **Un solo formato de hoja:** todas las imágenes salen del mismo generador (4 columnas y la derivación II como tira larga). Fotos de otros electrocardiógrafos o formatos pueden andar peor.
- **Sin validación externa** con datos de otra institución.
- "Normal" significa la superclase NORM de PTB-XL, no un ECG revisado por un cardiólogo para este proyecto.

## Estructura del repo

```
ecg-por-foto/
├── src/
│   ├── prepare_data.py    # archive/ → imágenes de 1024 px + manifest.csv con etiquetas
│   ├── make_splits.py     # train / val / test sin fuga de datos
│   ├── train.py           # entrenamiento, evaluación, figuras y modelo para la app
│   ├── pack_for_colab.py  # imágenes a 640 px + código en un zip para Colab
│   └── export_web.py      # PyTorch → ONNX float16 + modelo.json para la web
├── notebooks/
│   ├── 01_exploracion.ipynb          # análisis exploratorio del dataset
│   └── 03_entrenamiento_colab.ipynb  # entrenamiento en Google Colab (GPU T4)
├── reports/               # métricas y figuras del modelo final
├── web/                   # la página publicada en Hugging Face (sin model.onnx)
├── app/                   # versión con Gradio para correr local (sin model.pt)
└── requirements.txt
```

Los pesos entrenados no están en el repo por su tamaño. El modelo ONNX de la demo está en el [Space de Hugging Face](https://huggingface.co/spaces/salvadorcarranza/ecg-por-foto/tree/main).

## Cómo reproducirlo

```bash
git clone https://github.com/SalvadorCarranza/ecg-por-foto.git
cd ecg-por-foto
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Datos (no están en el repo):

1. Bajá el [ECG-Image-Database de Kaggle](https://www.kaggle.com/datasets/physionet/ecg-image-database) y descomprimilo en `../archive`.
2. Bajá `ptbxl_database.csv` y `scp_statements.csv` de [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) a `data/ptbxl/`.

Después:

```bash
python src/prepare_data.py --src ../archive    # imágenes + data/processed/manifest.csv
python src/make_splits.py                      # data/processed/splits.csv
python src/train.py --per-record 0 --epochs 12 --batch-size 24   # ideal con GPU NVIDIA
python src/export_web.py                       # web/model.onnx + web/modelo.json
python -m http.server 8000 -d web              # abrir http://localhost:8000
```

Para entrenar en Google Colab: `python src/pack_for_colab.py` arma `data/ecg_colab.zip`. Subilo a `MyDrive/ARIELCITO` en Google Drive y seguí `notebooks/03_entrenamiento_colab.ipynb`.

## Próximos pasos (v2)

- Estimar la frecuencia cardíaca en lpm y detectar fibrilación o aleteo auricular y extrasístoles.
- Sumar al entrenamiento imágenes sintéticas de los ~17.000 ECGs de entrenamiento de PTB-XL, generadas con ECG-Image-Kit en distintos formatos de hoja.
- Comparar arquitecturas y resolución (512 contra 768 px).
- Validación externa con fotos de otra fuente.

## Datos y créditos

- **ECG-Image-Database:** Reyna et al., 2024. [arXiv:2409.16612](https://arxiv.org/abs/2409.16612).
- **PTB-XL:** Wagner et al., 2020, *Scientific Data*. [PhysioNet](https://physionet.org/content/ptb-xl/1.0.3/).
- **ECG-Image-Kit:** Shivashankara et al., 2024, *Physiological Measurement*. Es la herramienta con la que se generaron las hojas del dataset.
- **timm** (ConvNeXt), **ONNX Runtime Web** y la tipografía **Archivo** (Omnibus-Type, SIL Open Font License).

El código está bajo licencia MIT (ver [LICENSE](LICENSE)). Los datos y las imágenes de ejemplo vienen de los datasets citados y mantienen sus propias licencias.

---

Hecho por **Salvador Carranza**, ingeniero biomédico.
