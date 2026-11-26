# RSNA Knee Abnormality Detection

My solo entry to the RSNA Knee Abnormality Detection competition on Kaggle (2026). The task is to predict 12 knee findings from MRI studies, with only a small number of studies labelled directly.

**Best submission: 0.909 macro AUC on the private leaderboard (0.922 public), from an equal-weight ensemble of seven models.**

## Contents

- [The problem](#the-problem)
- [Pipeline](#pipeline)
- [Labels](#labels)
- [Image preprocessing](#image-preprocessing)
- [Model](#model)
- [Training](#training)
- [Ensemble and inference](#ensemble-and-inference)
- [Results](#results)
- [Limitations](#limitations)
- [Repository layout](#repository-layout)
- [Running the code](#running-the-code)
- [Data and credits](#data-and-credits)

## The problem

Each study is a set of DICOM MRI series of one knee. The model outputs a probability for each of these findings:

| Group | Findings |
|---|---|
| Ligaments | ACL, MCL |
| Menisci | Medial meniscus, lateral meniscus |
| Osteoarthritis | Medial, lateral, patellofemoral |
| Other | Effusion, synovitis, Baker's cyst, contusion, fracture |

The metric is the mean of the 12 per-label AUCs (macro AUC).

The main difficulty is labelling. Only 58 of the 4,407 training studies (1.3%) have ground-truth labels. The rest come with a free-text radiology report, and the reports are in several languages.

## Pipeline

```mermaid
flowchart LR
    R[Radiology reports] --> L[Soft or partial labels]
    M[MRI series] --> P[Slice sampling and normalisation]
    P --> C[Shared 2D backbone on every slice]
    C --> Q[Mean and max pooling over slices]
    Q --> H[12-label head]
    L --> T[Masked BCE loss]
    H --> T
    H --> E[Average of 7 models at inference]
```

## Labels

### Rule-based labeller (my first approach)

`src/report_labeler.py` turns report text into labels using keyword and negation matching.

- **Languages:** term lists cover English, Spanish, French, German, Dutch, Turkish, Croatian/Serbian, Greek and Bulgarian. Text and patterns are accent-stripped before matching.
- **Negation:** handled both before and after a term, because some languages put the negating verb last.
- **Findings such as effusion or fracture:** the pathology term itself is the trigger.
- **Structures such as the ACL or a meniscus:** a report may mention these even when they are normal, so a pathology word must appear in the same sentence. A clear "intact" style statement counts as a negative.
- **Osteoarthritis:** a section-aware pass uses compartment headers to assign the findings listed below them.
- **Unknowns:** if a report does not settle a finding, it stays unknown. There is one exception for findings that some reports mention only when present: a detailed report that says nothing about one of them gets a low soft target. This stops a language or site from becoming a shortcut for the label.

### Consensus labels (final models)

The final models were trained on a **publicly shared consensus of six LLM-read label sets** instead of my rule extractor. I did not create those label sets. The targets are soft values and cover every study.

Scored against the 58 ground-truth studies:

| Label source | Macro AUC |
|---|---|
| My rule-based extractor | 0.788 |
| Public LLM consensus | 0.889 |

This gap was the reason for switching.

## Image preprocessing

Implemented in `src/dataset.py` (the `v2` option used by the final models):

1. **Series selection.** The sagittal models prefer a sagittal, fluid-sensitive series and fall back step by step if there is none. The axial models take an axial series, preferring a fluid-sensitive one, and fall back to the default choice if a study has no axial series.
2. **Slice sampling.** 24 slices are taken from the central 70% of the stack, since the ends are mostly soft tissue and air.
3. **Normalisation.** One 1st to 99.5th percentile clip is applied to the whole volume. My first version scaled each slice separately, which stretched near-empty slices into noise.
4. **Resize and cache.** Slices are resized to 224 x 224. Processed volumes are cached as 8-bit arrays because DICOM decoding dominated epoch time.

## Model

A 2.5D classifier (`SliceCNN` in `src/model.py`):

- A single 2D backbone, pretrained on ImageNet, runs on each of the 24 slices.
- The first convolution is adapted to one grayscale channel by summing the pretrained RGB filters, which keeps the learned edge and blob detectors.
- Inputs are standardised to roughly match ImageNet-normalised grayscale.
- Slice features are **mean and max pooled**, then joined. Max pooling keeps a finding that shows on only a few slices from being averaged away.
- A linear head outputs 12 logits.

## Training

| Setting | ResNet18 | ConvNeXt-Tiny |
|---|---|---|
| Batch size | 8 | 4 |
| Peak learning rate | 3e-4 | 2e-4 |
| Epochs | 8 | 8 |
| Optimiser | AdamW, weight decay 1e-4 | AdamW, weight decay 1e-4 |
| Schedule | One-cycle | One-cycle |

- **Loss:** binary cross-entropy with a mask, so unknown labels are not treated as negatives.
- **Augmentation:** small intensity changes and shifts. There are no flips, because mirroring a knee scan swaps anatomical sides.
- **Mixed precision** on GPU.
- **Hold-out:** the 58 ground-truth studies were never used to train the final models.

## Ensemble and inference

The final submission averages the sigmoid outputs of seven models with equal weights. Each model uses its last-epoch weights. Runs that share a configuration (for example `v10a`, `v10b` and `v10c`) are separate training runs of the same code.

Inference ran on CPU with no internet. If one input view fails to load for a study, the models using the other view are averaged. If every view fails, the study gets 0.5 for each label.

## Results

### Individual models on the 58 held-out studies

| Run | Backbone | View | Macro AUC |
|---|---|---|---|
| v10a | ResNet18 | Sagittal | 0.8807 |
| v10b | ResNet18 | Sagittal | 0.8789 |
| v10c | ResNet18 | Sagittal | 0.8825 |
| v11a | ConvNeXt-Tiny | Sagittal | 0.8933 |
| v11b | ConvNeXt-Tiny | Sagittal | 0.8904 |
| v12x_a | ResNet18 | Axial | 0.8660 |
| v12x_b | ResNet18 | Axial | 0.8653 |
| **Ensemble** | All seven | Both | **0.9049** |

The ensemble scored higher than any single model.

### Leaderboard progression

| Submission | Training labels | Public AUC | Private AUC |
|---|---|---|---|
| 11-model ensemble (ResNet18 and ResNet34, sagittal and axial) | My rule extractor | 0.876 | 0.859 |
| 2 x ResNet18 | LLM consensus | 0.900 | 0.891 |
| 7-model ensemble | LLM consensus | **0.922** | **0.909** |

Two models trained on the better labels beat eleven models trained on my rule-based labels. In this project, better labels were worth more than more models.

## Limitations

- The validation set has only 58 studies, so differences of a few thousandths between runs are likely noise. It was also used to compare approaches, so treat its scores as optimistic.
- The final training labels come from other people's public work.
- Each model sees one series per study, and views are combined only by averaging predictions.
- `src/` also contains options that the final ensemble does not use, including a multi-plane network, a three-adjacent-slice input and DINOv2 backbones.

## Repository layout

| Path | Contents |
|---|---|
| `src/dataset.py` | DICOM loading, series selection, preprocessing and datasets |
| `src/model.py` | 2.5D and multi-plane models |
| `src/train.py` | Masked loss, augmentation, training and evaluation |
| `src/report_labeler.py` | Multilingual rule-based report labeller |
| `notebooks/01_eda.ipynb` | Label prevalence and series metadata |
| `notebooks/02_baseline_train.ipynb` | Baseline 2.5D CNN |
| `notebooks/03_report_weak_labels.ipynb` | Weak labels from reports |
| `notebooks/final/train_*.ipynb` | The seven final training runs |
| `notebooks/final/infer_ens7.ipynb` | Final ensemble inference |

## Running the code

1. Join the competition on Kaggle and accept its rules.
2. Install the dependencies with `pip install -r requirements.txt`. The optional DINOv2 backbones also need `transformers`.
3. Run the training notebooks as Kaggle Notebooks with the competition data attached. They import `src/`, which you can attach as a Kaggle dataset.

The notebooks in `final/` expect the consensus label file, and the inference notebook also expects trained weights. Neither is published here, so the final submission cannot be reproduced from this repository alone.

## Data and credits

- The competition data and reports belong to their owners. None of it is included here, and notebook outputs have been cleared.
- The consensus labels come from LLM-read report labels shared publicly on Kaggle by other participants.
- The backbones are pretrained models from torchvision.
