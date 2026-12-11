# Diabetic Retinopathy Severity Grading with Deep Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sadia-Sultana-Tithi/Diabetic-Retinopathy-Grading/blob/main/diabetic_retinopathy_grading.ipynb)
![PyTorch](https://img.shields.io/badge/PyTorch-deep%20learning-EE4C2C?logo=pytorch&logoColor=white)
![timm](https://img.shields.io/badge/timm-EfficientNet--B0-blue)
![Level](https://img.shields.io/badge/level-advanced-red)

Diabetic retinopathy (DR) is a leading cause of preventable blindness. This project trains a convolutional neural network
to **grade retinal fundus photographs on the 0–4 clinical severity scale**. The aim is to grade *severity*, not just answer yes or no.

| Grade | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Meaning | No DR | Mild | Moderate | Severe | Proliferative |

## Results (held-out test set, 550 images)

| Metric | Value |
|---|---|
| **Quadratic weighted kappa (QWK)** | **0.867** (95 % CI 0.840–0.890) |
| Prediction within ±1 grade | 96.5 % |
| Referable DR (grade ≥ 2): ROC-AUC | 0.971 |
| Referable DR: sensitivity / specificity | 0.888 / 0.920 |

<p align="center"><img src="figures/confusion_matrix.png" width="85%"></p>

Most errors are between **neighbouring grades**. The model separates healthy eyes from diseased ones very reliably, and the
hardest distinctions are mild vs moderate and moderate vs severe, as they are for human graders.

<p align="center"><img src="figures/gradcam.png" width="95%"></p>

## Data

**APTOS 2019 Blindness Detection** (Asia Pacific Tele-Ophthalmology Society; images from Aravind Eye Hospital, India).
It has 3,662 fundus photos, each graded 0–4 by a clinician. The images are loaded from the Hugging Face mirror
[`bumbledeep/aptos`](https://huggingface.co/datasets/bumbledeep/aptos), resized to 224 × 224 (MIT licence).

| Grade | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Images | 1,805 | 370 | 999 | 193 | 295 |

## Method

1. **Stratified 70/15/15 split** into train, validation and test sets. The test set is used once.
2. **Ben Graham pre-processing**: subtract a Gaussian-blurred copy to correct uneven lighting and enhance lesions, then mask the circular field of view.
3. **Augmentation**: flips, rotation by up to 180° (the retina has no fixed orientation), slight zoom, and brightness/contrast jitter.
4. **Model**: ImageNet-pretrained **EfficientNet-B0** (`timm`) with a new **5-output head**. The head is trained first, then the whole network is fine-tuned with OneCycle learning-rate scheduling and mixed precision on a GPU.
5. **Loss**: class-balanced, label-smoothed cross-entropy, to offset the heavy imbalance between grades.
6. **Ordinal decoding**: the expected grade Σ k·pₖ is cut into five grades at four cut-points tuned on validation data to maximise QWK. This is compared with argmax.
7. **Evaluation**: QWK (the APTOS competition metric), recall per grade, confusion matrix, bootstrap CIs, a "referable DR" view, and **Grad-CAM** explanations.

![Pre-processing](figures/ben_graham_preprocessing.png)

## Run it

**Google Colab:** click the badge, choose *Runtime → Change runtime type → T4 GPU*, then *Runtime → Run all* (about 15 minutes).

**Locally (with an NVIDIA GPU):**
```bash
git clone https://github.com/Sadia-Sultana-Tithi/Diabetic-Retinopathy-Grading.git
cd Diabetic-Retinopathy-Grading
# install PyTorch with CUDA first: see https://pytorch.org/get-started/locally/
pip install -r requirements.txt
jupyter notebook diabetic_retinopathy_grading.ipynb
```
The notebook detects the GPU automatically and uses longer training (3 + 15 epochs) than the saved CPU run (2 + 8 epochs).
Set `QUICK_RUN = True` for a short smoke test.

## Repository structure
```
├── diabetic_retinopathy_grading.ipynb   # full pipeline, executed with outputs
├── figures/                             # figures used in this README
├── requirements.txt
└── README.md
```

## Limitations
- Single-source data at reduced resolution (224 px), so very small lesions are partly lost.
- One clinician's grade per image, so the labels contain some noise.
- No external validation: this is a research and portfolio project, **not a medical device**.

## Reference
Karthik, Maggie, Sohier Dane. *APTOS 2019 Blindness Detection*. Kaggle, 2019.

## Author
**Sadia Sultana**
