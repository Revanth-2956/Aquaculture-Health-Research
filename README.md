# Disease Detection and Sustainable Health Management in Aquaculture Farming

Research reproducibility repository | Mididodla Revanth Sai | KL University, B.Tech ECE

This project evaluates two **independent** public aquaculture datasets using CPU-compatible machine learning. The objective is to assess environmental estimation and image-based health screening, then outline a conservative, human-supervised farm management framework. It is not a validated clinical diagnostic or an operational farm control system.

## Research problem

Disease and environmental stress can harm fish health, production and sustainability. Farmers need timely evidence to decide when to investigate, check sensors or seek professional diagnosis. Water-quality readings and photographs provide different information: neither can independently establish the cause of disease. This project evaluates what relatively lightweight methods achieve and, importantly, where they fail.

## Datasets

| Dataset | Source and version | Records used | Purpose |
|---|---|---:|---|
| Environmental Parameters in Aquaculture: Temperature, pH, Oxygen, and Turbidity Measurements | [Mendeley Data v1](https://doi.org/10.17632/8s73jfvgr5.1), Montería, Colombia | 37,284 rows; 6,214 IDs | Estimate the recorded oxygen target |
| MatsyaDx-BD: An image dataset of freshwater fish diseases from aquaculture farms in Bangladesh | [Mendeley Data v2](https://doi.org/10.17632/sxkynv9t7n.2) | 2,137 photos; 86 specimen groups | Four-class fish health screening |

Raw archives are not bundled. Follow [dataset download and extraction instructions](datasets/README.md). The datasets originate in different countries and have no shared specimen or pond key; they are **not fused** or used to infer causal disease–water-quality relationships.

### Fish dataset distribution

| Label | Images | Specimen groups |
|---|---:|---:|
| Bacterial Gill Diseases | 275 | 27 |
| Bacterial Red Diseases | 653 | 35 |
| Epizootic Ulcerative Syndrome (EUS) | 332 | 14 |
| Healthy Fish | 877 | 10 |
| Total | 2,137 | 86 |

![Fish dataset distribution](graphs/fish_dataset_distribution.png)

![Original dataset samples](graphs/fish_original_dataset_samples.png)

Photographs: Salam et al., MatsyaDx-BD v2, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [source](https://doi.org/10.17632/sxkynv9t7n.2). Selected, resized and arranged in a four-panel figure by the project; not new clinical diagnoses. Exact image paths and hashes are provided in [fish_photo_sources.csv](results/fish_photo_sources.csv).

## Methodology

### A. Water-quality analysis

1. Audit the workbook: 37,284 rows, ten columns, no missing cells or full-row duplicates. Six records occur for each of 6,214 IDs; the ID is a grouping key and its biological meaning is not assumed.
2. Use `temperatura_scaled`, `ph`, `turbidez` and `hour` to estimate `oxigeno_scaled`. Do not use duplicate oxygen representations as predictors. The workbook's transformed pH and turbidity are not interpreted as physical units.
3. GroupShuffleSplit (80:20, seed 42): 29,826 training and 7,458 test rows; no ID overlap.
4. Compare mean Dummy Regressor, ordinary least squares, Random Forest (100 trees, minimum leaf 5, seed 42). Independently summarize five-fold GroupKFold on the complete dataset.
5. Save MAE, RMSE, R², predictions, fold scores and figures. This is retrospective estimation, not future forecasting or disease prediction.

### B. Fish disease classification

1. Match all 2,137 images to the metadata file; verify readability and SHA-256 content. No missing, corrupt or exact-duplicate images were found in the original run. Near-duplicates were not exhaustively investigated.
2. Assign specimen group from the full metadata path excluding filename; multiple photos of one fish never cross train/test partitions.
3. Apply EXIF orientation, RGB conversion, Lanczos resize to 128 × 128, and normalization to [0, 1].
4. Compute grayscale HOG (9 orientations, 16 × 16 pixels/cell, 2 × 2 cells/block, L2-Hys, 1,764 values) and normalized HSV histograms (16 bins per channel, 48 values). Concatenate into 1,812 features per photograph.
5. Split the 86 unique specimen groups using stratified five-fold CV (shuffled, seed 42). Fit Dummy Classifier, SVM (training-only StandardScaler, RBF kernel, C=1, gamma=scale), and Random Forest (100 trees, min leaf 2, seed 42). Inverse image-count training weights give each training specimen equal total weight.
6. Score out-of-fold predictions at image level; aggregate by majority vote per specimen (lexicographic first label breaks ties). Report accuracy, balanced accuracy, macro precision/recall/F1, confusion matrices and fold variability.
7. Collapse four-class predictions to healthy vs diseased for a **post-hoc exploratory screening** analysis; it is not a separately trained binary model or clinical diagnostic.

## Results from the original experiments

### Environmental estimation (held-out IDs)

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Mean Dummy | 0.168619 | 0.211535 | -0.000232 |
| Linear Regression | 0.164819 | 0.207191 | 0.040430 |
| Random Forest | 0.169096 | 0.212528 | -0.009639 |

Linear regression has the lowest error, but explains only around 4% of recorded target variance. The forest does not outperform the simple baseline. Five-fold grouped mean RMSE for linear regression is 0.208517.

![Water regression](graphs/water_quality_comparison.png)
![Grouped validation](graphs/water_quality_cv.png)
![Actual and estimated values](graphs/water_quality_actual_vs_predicted.png)

### Fish classification (pooled out-of-fold predictions)

| Model | Image accuracy | Specimen accuracy | Specimen macro F1 |
|---|---:|---:|---:|
| Dummy | 30.56% | 40.70% | 14.46% |
| SVM | 70.61% | 67.44% | 59.82% |
| Random Forest | 69.07% | 55.81% | 43.66% |

![Classification performance](graphs/fish_model_performance.png)
![Specimen confusion matrices](graphs/fish_confusion_specimen.png)
![Image confusion matrices](graphs/fish_confusion_image.png)

SVM binary screening: 70 true positives, 10 true negatives, 0 false positives, 6 false negatives; sensitivity 92.11%, specificity 100% (only ten healthy specimens), accuracy 93.02%, negative predictive value 62.50%. The always-diseased dummy achieves 88.37% accuracy in this imbalanced cohort. SVM EUS specimen recall is 14.29%. Do not interpret high binary accuracy as clinical reliability or use a negative prediction to rule out disease.

## Proposed sustainable management framework

![Separate environmental and image-screening pathways](graphs/proposed_management_architecture.png)

Keep calibrated sensor monitoring and image screening separate. Escalate abnormalities for human observation and aquatic-health professional assessment, including laboratory confirmation when appropriate. Prevention, biosecurity, feed management and responsible resource use are priorities. This diagram is conceptual; no field deployment, treatment benefit, mortality reduction, or resource savings were measured.

## Repository contents

```text
aquaculture-health-research/
├── README.md                 # Research overview, workflow and results
├── datasets/README.md        # Source links, extraction and layout
├── docs/experiment_register.md
├── scripts/                  # Eight original Python experiment scripts
│   ├── water_quality.py
│   ├── water_quality_cv.py
│   ├── water_quality_graphs.py
│   ├── fish_dataset_audit.py
│   ├── fish_feature_extraction.py
│   ├── fish_classification.py
│   ├── fish_analysis.py
│   ├── fish_research_figures.py
│   ├── audit_water_dataset.py # Added reproducibility helper
│   └── verify_results.py     # Added evidence-check helper
├── results/                  # Original saved logs, feature cache and CSVs
├── graphs/                   # Original output plots and conceptual diagram
├── requirements.txt          # Core dependency versions
├── requirements-lock.txt     # Original environment snapshot
└── .gitignore
```

## Run the code

Python 3.10 was used in the original execution. Open a terminal **at the extracted repository root**, not inside scripts. On Windows PowerShell:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\verify_results.py
```

The verification script recomputes headline metrics from saved evidence and checks specimen-fold coverage; raw datasets are not needed for this check. It does not retrain models.

**Before rerunning experiments, preserve the original results and graphs in a separate copy.** Scripts overwrite their output files. To run from raw inputs, first follow [datasets/README.md](datasets/README.md), then use:

```powershell
.\.venv\Scripts\python.exe scripts\audit_water_dataset.py
.\.venv\Scripts\python.exe scripts\water_quality.py
.\.venv\Scripts\python.exe scripts\water_quality_cv.py
.\.venv\Scripts\python.exe scripts\water_quality_graphs.py
.\.venv\Scripts\python.exe scripts\fish_dataset_audit.py
.\.venv\Scripts\python.exe scripts\fish_feature_extraction.py
.\.venv\Scripts\python.exe scripts\fish_classification.py
.\.venv\Scripts\python.exe scripts\fish_analysis.py
.\.venv\Scripts\python.exe scripts\fish_research_figures.py
.\.venv\Scripts\python.exe scripts\verify_results.py
```

For classification only, the saved compressed feature matrix is already present; run fish_classification.py and fish_analysis.py without the full image archive. The photo montage script does require original images. On Linux/macOS use `python3 -m venv .venv` and `./.venv/bin/python` instead of the Windows interpreter path. Exact timings and small floating-point or model differences may vary by library version and machine.

See the [experiment register](docs/experiment_register.md) for each script's inputs, outputs and interpretation.

## Limitations, reproducibility and attribution

- Results are from the original executed experiments. Saved predictions were checked independently, and water regression was rerun with minor version-sensitive differences; raw fish feature extraction was not independently repeated.
- No external farm-level validation or independent clinical gold standard was used. Whole-image features can capture background, species and acquisition effects. Binary screening misses diseased fish. The environmental model is weak and is not a safety alarm.
- The original fixed seeds, code and evidence are supplied. The two extra helper scripts were written for this package, not part of the original timed experiments. The original dependency records remain in `requirements-lock.txt` and `results/fish_environment.txt`.
- Dataset publishers retain their respective rights. Download raw data from the source pages; check their stated terms before redistributing any dataset-derived artifacts. Sample photos are attributed above. The unpublished manuscript is kept separately; confirm institutional permission before public release. No license is assigned to project code without the author's decision.

### Selected research references

- [FAO, The State of World Fisheries and Aquaculture 2024](https://doi.org/10.4060/cd0683en)
- [Patil et al., Economic loss due to diseases in Indian shrimp farming](https://doi.org/10.1016/j.aquaculture.2020.736231)
- [Dalal and Triggs, Histograms of oriented gradients](https://doi.org/10.1109/CVPR.2005.177)
- [Cortes and Vapnik, Support-vector networks](https://doi.org/10.1007/BF00994018)
- [Breiman, Random forests](https://doi.org/10.1023/A:1010933404324)
- [Pedregosa et al., Scikit-learn](https://www.jmlr.org/papers/v12/pedregosa11a.html)
