# RSNA Knee Abnormality Detection

My solo entry to the RSNA Knee Abnormality Detection competition on Kaggle (2026). The task is to predict 12 knee findings from MRI studies: ACL, MCL, medial and lateral meniscus, medial, lateral and patellofemoral osteoarthritis, effusion, synovitis, Baker's cyst, contusion and fracture. The metric is macro-averaged AUC.

## Result

| Submission | Public AUC | Private AUC |
|---|---|---|
| 7-model ensemble (3 ResNet18 and 2 ConvNeXt-Tiny on sagittal, 2 ResNet18 on axial) | 0.922 | 0.909 |
| 2 x ResNet18 | 0.900 | 0.891 |

## Approach

- **2.5D model.** A shared 2D backbone runs on 24 slices from a series, and the per-slice features are mean and max pooled before a 12-label head. Max pooling stops a finding that appears on only a few slices from being averaged away.
- **Weak labels.** Only 58 of the 4,407 training studies come with ground-truth labels. The rest have a free-text radiology report. `src/report_labeler.py` is a rule-based labeller I wrote for these multilingual reports, using keyword and negation matching.
- **Masked loss.** The labeller leaves a finding unknown when the report does not settle it, and the loss skips unknown entries so they are not counted as negatives.
- **Final training labels.** The final models were trained on a publicly shared consensus of six LLM-read label sets, not on the output of my rule-based labeller. I did not create those label sets.
- **Validation.** The 58 ground-truth studies were held out from training the final models.
- **Ensemble.** An equal-weight average of the seven models.

## Layout

- `src/` - dataset loading, models, training utilities and the report labeller
- `notebooks/01_eda.ipynb` - label prevalence and series metadata
- `notebooks/02_baseline_train.ipynb` - baseline 2.5D CNN
- `notebooks/03_report_weak_labels.ipynb` - weak labels from reports
- `notebooks/final/` - training notebooks for the seven final models and the ensemble inference notebook

## Data

No competition data, report text, label files or model weights are included in this repository, and notebook outputs have been cleared. To run the code, join the competition on Kaggle and accept its rules. The `train_*` and inference notebooks are written to run as Kaggle Notebooks with the competition data attached, and they expect the label files and weights as separate Kaggle datasets that are not published here.
