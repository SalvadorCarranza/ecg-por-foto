<p align="right"><a href="README.md">Español</a> · <strong>English</strong></p>

# ECG por foto

**Multi-label classification of 12-lead electrocardiograms from photographs of paper recordings, with inference running entirely in the browser.**

[![Demo](https://img.shields.io/badge/Demo-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://salvadorcarranza-ecg-por-foto.static.hf.space)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![ONNX Runtime Web](https://img.shields.io/badge/ONNX%20Runtime-Web-005CED?logo=onnx&logoColor=white)

![Grad-CAM maps on four ECGs from the test set](reports/gradcam.png)

<sub>Grad-CAM maps on four ECGs from the test set, with the predicted and the true class. Activations concentrate on the waveforms rather than on the header text.</sub>

> **Intended use.** Research and professional portfolio project. It is not a medical device: it has not been clinically validated or cleared by any regulatory authority (ANMAT, FDA or CE marking), and it must not be used for diagnosis or clinical decision-making.

## Overview

In many clinical settings, electrocardiograms are archived and shared on paper, and often only a photograph of the tracing is available. This project develops a classifier that takes an image of a 12-lead ECG, scanned or photographed, and estimates the probability of five diagnostic superclasses defined in PTB-XL: normal ECG (NORM), myocardial infarction (MI), ST/T changes (STTC), conduction disturbances (CD) and hypertrophy (HYP).

The work extends the author's undergraduate thesis, which addressed binary classification of a single condition, to a multi-label problem with images acquired under real-world conditions.

**Highlights**

- End-to-end, reproducible pipeline: data preparation, patient-level split, training, evaluation, export and deployment.
- ECG-level evaluation on 201 records from patients unseen during training, with a macro AUROC of 0.889.
- Data augmentation tailored to photographs of paper, and shortcut-learning control through header masking and Grad-CAM.
- Local inference with ONNX Runtime Web (WebGPU or WebAssembly): the image is never sent to a server.

## Demo

- **Web app:** https://salvadorcarranza-ecg-por-foto.static.hf.space
- **Space repository:** https://huggingface.co/spaces/salvadorcarranza/ecg-por-foto

## Results

The test set comprises 201 ECGs (1,446 images) with no patients in common with the training and validation sets. The probability assigned to each ECG is the average of the predictions over all of its images. Per-class decision thresholds were selected on the validation set by maximizing F1.

| Class | Positive cases | AUROC | Sensitivity | Specificity | F1 |
|---|---:|---:|---:|---:|---:|
| Normal ECG (NORM) | 96 | 0.947 | 0.875 | 0.876 | 0.870 |
| Myocardial infarction (MI) | 44 | 0.871 | 0.750 | 0.841 | 0.647 |
| ST/T changes (STTC) | 39 | 0.891 | 0.795 | 0.840 | 0.646 |
| Conduction disturbances (CD) | 52 | 0.860 | 0.654 | 0.933 | 0.708 |
| Hypertrophy (HYP) | 23 | 0.876 | 0.739 | 0.848 | 0.507 |
| **Macro average** | | **0.889** | **0.763** | **0.868** | **0.676** |

- **Image-level evaluation.** Without aggregating per ECG, the macro AUROC is 0.873.
- **Robustness to capture conditions.** The image-level macro AUROC stays between 0.859 and 0.893 across the dataset's 10 image types (digital distortions, scans, phone or screen photographs, stained or mold-damaged paper).
- **Reference.** Models operating on the digital signal of PTB-XL reach a macro AUROC of about 0.93 on these superclasses ([Strodthoff et al., 2021](https://arxiv.org/abs/2004.13701)). The comparison is not direct, because the test set is different, but it gives a sense of the information lost through printing and photographic capture.

<p align="center">
  <img src="reports/roc_test.png" width="44%" alt="Per-class ROC curves on the test set">
  <img src="reports/curvas.png" width="54%" alt="Training and validation loss, and validation macro AUROC per epoch">
</p>

<p align="center"><sub>Left: per-class ROC curves on the test set. Right: training and validation loss, and validation macro AUROC per epoch.</sub></p>

Overfitting appears after epoch 5: the validation loss increases while the AUROC plateaus. The epoch 6 checkpoint was kept (validation macro AUROC of 0.926), and early stopping halted training at epoch 10.

## Methodology

```
ECG image ─► letterbox 512 px ─► ConvNeXt-Tiny ─► 5 probabilities ─► per-class threshold
                                        └─────────► Grad-CAM
```

### Data

The project uses [ECG-Image-Database](https://arxiv.org/abs/2409.16612), which contains images of 1,977 ECGs (977 from PTB-XL and 1,000 from Emory Healthcare) generated from the original signals: versions with digital distortions, printed sheets scanned or photographed with different phones, screen photographs, and deliberately degraded paper (stains, moisture, mold). The 1,888 ECGs with at least one diagnostic superclass were included, totaling 13,276 images.

### Labels

For PTB-XL records, the diagnostic SCP codes were grouped into the dataset's five official superclasses. For Emory records, the labels in the WFDB header (`.hea`) were used, merging acute and old infarction into MI. The problem is multi-label: a single ECG can belong to several superclasses.

### Data split

The split was performed at the patient level: all images of an ECG, and all ECGs of the same patient, belong to a single set. PTB-XL's official folds were kept (fold 9 for validation and fold 10 for test); Emory records were split with stratification by label combination. An automated check ensures that no patient appears in more than one set.

| Set | ECGs | Images |
|---|---:|---:|
| Training | 1,507 | 10,588 |
| Validation | 180 | 1,242 |
| Test | 201 | 1,446 |

### Model

ConvNeXt-Tiny pretrained on ImageNet-22k and fine-tuned on ImageNet-1k (`convnext_tiny.fb_in22k_ft_in1k`, [timm](https://github.com/huggingface/pytorch-image-models)), with 28 million parameters. Full fine-tuning was performed with one sigmoid output per class.

### Training

| Parameter | Value |
|---|---|
| Input | 512 px with *letterboxing* (no distortion), ImageNet normalization |
| Loss function | Binary cross-entropy with `pos_weight` = √(negatives / positives) per class |
| Optimizer | AdamW, learning rate 2·10⁻⁴, *weight decay* 0.05 |
| Schedule | 1 epoch of linear *warmup* followed by cosine decay to 0 |
| Batch and regularization | 24 images, mixed precision (fp16), *gradient clipping* 2.0, *drop path* 0.1 |
| Stopping | Up to 12 epochs, *early stopping* with patience 4 on the ECG-level validation macro AUROC |
| Hardware | NVIDIA T4 GPU (Google Colab), about 9 minutes per epoch |

### Data augmentation

The transformations reproduce the variations typical of a photograph of paper:

- **Header masking** (probability 0.5). The sheet includes an identifier, age, sex, date and, in some cases, a QR code; hiding it prevents the model from learning shortcuts unrelated to the waveform.
- **Capture variations:** 90° rotations and small rotations (±3°), perspective, JPEG recompression, brightness, contrast and color changes, blur and grayscale.
- **No horizontal flipping**, since it would reverse the lead order and the time direction of the tracing.

### Decision thresholds

For each class, the threshold that maximizes F1 on the validation set was selected. The test set was not involved in any modeling decision.

### Explainability

Grad-CAM maps were computed on the last convolutional stage. Because the model's head is global average pooling → LayerNorm → linear layer, the gradient has a closed-form expression, and the map is also computed in the browser, without automatic differentiation.

### Deployment

The model was exported to ONNX (opset 17) with float16 weights (56 MB), with a maximum difference of 4.3·10⁻⁴ in the probabilities relative to PyTorch. The web app is a static page hosted on Hugging Face Spaces that runs the model with ONNX Runtime Web: WebGPU when available and WebAssembly as a fallback. On a MacBook Air with Apple silicon, inference takes between 0.2 and 0.4 s per image with WebGPU.

## Limitations

- The test set (201 ECGs) implies considerable uncertainty in the per-class metrics, particularly for hypertrophy (23 positive cases).
- All images come from the same sheet generator (four columns and lead II as the rhythm strip). Performance with other print layouts and other electrocardiographs has not been evaluated.
- No external validation with data from another institution is available yet.
- The "normal" class corresponds to PTB-XL's NORM superclass, not to an independent cardiology review.

## Reproducibility

### Environment

```bash
git clone https://github.com/SalvadorCarranza/ecg-por-foto.git
cd ecg-por-foto
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Data

The data are not distributed with the repository.

1. Download [ECG-Image-Database](https://www.kaggle.com/datasets/physionet/ecg-image-database) and extract it to `../archive`.
2. Download `ptbxl_database.csv` and `scp_statements.csv` from [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) into `data/ptbxl/`.

### Running

```bash
python src/prepare_data.py --src ../archive    # images and data/processed/manifest.csv
python src/make_splits.py                      # data/processed/splits.csv
python src/train.py --per-record 0 --epochs 12 --batch-size 24   # an NVIDIA GPU is recommended
python src/export_web.py                       # web/model.onnx and web/modelo.json
python -m http.server 8000 -d web              # http://localhost:8000
```

To train on Google Colab, `python src/pack_for_colab.py` creates `data/ecg_colab.zip`. The file must be placed in `MyDrive/ARIELCITO`, and training is run from `notebooks/03_entrenamiento_colab.ipynb`.

The trained weights are not included because of their size. The ONNX model used by the demo is available in the [Hugging Face Space](https://huggingface.co/spaces/salvadorcarranza/ecg-por-foto/tree/main).

## Repository structure

```
ecg-por-foto/
├── src/
│   ├── prepare_data.py    # images resized to 1024 px and manifest.csv with labels
│   ├── make_splits.py     # patient-level training/validation/test split
│   ├── train.py           # training, evaluation, figures and model for the app
│   ├── pack_for_colab.py  # data and code package for Google Colab
│   └── export_web.py      # export to float16 ONNX and metadata for the web app
├── notebooks/
│   ├── 01_exploracion.ipynb          # exploratory analysis of the dataset
│   └── 03_entrenamiento_colab.ipynb  # training on Google Colab
├── reports/               # metrics and figures of the final model
├── web/                   # static web app (Hugging Face Spaces)
├── app/                   # alternative Gradio interface for local use
└── requirements.txt
```

## Future work

- Heart-rate estimation and detection of atrial fibrillation or flutter and of premature beats.
- Training with synthetic images generated with ECG-Image-Kit from the ~17,000 training ECGs of PTB-XL, with a variety of sheet layouts.
- Comparison of architectures and input resolution (512 vs. 768 px).
- External validation with images from other sources.

## References

- Reyna, M. A., et al. (2024). *ECG-Image-Database: A dataset of ECG images with real-world imaging and scanning artifacts; a foundation for computerized ECG image digitization and analysis.* [arXiv:2409.16612](https://arxiv.org/abs/2409.16612).
- Wagner, P., et al. (2020). *PTB-XL, a large publicly available electrocardiography dataset.* Scientific Data, 7, 154. [PhysioNet](https://physionet.org/content/ptb-xl/1.0.3/).
- Shivashankara, K. K., et al. (2024). *ECG-Image-Kit: A synthetic image generation toolbox to facilitate deep learning-based electrocardiogram digitization.* Physiological Measurement, 45(5), 055019. [doi:10.1088/1361-6579/ad4954](https://doi.org/10.1088/1361-6579/ad4954).
- Strodthoff, N., et al. (2021). *Deep learning for ECG analysis: Benchmarks and insights from PTB-XL.* IEEE Journal of Biomedical and Health Informatics, 25(5), 1519–1528. [arXiv:2004.13701](https://arxiv.org/abs/2004.13701).
- Liu, Z., et al. (2022). *A ConvNet for the 2020s.* CVPR. [arXiv:2201.03545](https://arxiv.org/abs/2201.03545).
- Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual explanations from deep networks via gradient-based localization.* ICCV. [arXiv:1610.02391](https://arxiv.org/abs/1610.02391).

## License

The code is released under the MIT License (see [LICENSE](LICENSE)). The data and sample images come from the cited datasets and retain their original licenses. The Archivo typeface (Omnibus-Type) is distributed under the SIL Open Font License.

## Author

**Salvador Carranza**, Biomedical Engineer (Universidad Nacional de Córdoba, Argentina).
