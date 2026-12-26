# Experiment register

All paths are relative to the repository root. Original results were recorded 25–26 December 2026. Original scripts are unchanged. The audit and verification helpers below were added to make the project easier to reproduce.

| Stage | Script (or original inline audit) | Main inputs | Evidence |
|---|---|---|---|
| E1 Water audit | water audit inline; added audit_water_dataset.py | Data IoTMLCQ.xlsx | dataset_audit.txt, duplicate_analysis.txt, dataset_checksum.txt |
| E2 Oxygen regression | water_quality.py | original workbook | water_quality_results.csv, water_quality_predictions.csv, water_quality_execution.txt, water_quality_comparison.png |
| E3 Grouped regression CV | water_quality_cv.py | original workbook | water_quality_cv_results.csv, water_quality_cv_folds.csv, water_quality_cv_execution.txt, water_quality_cv.png |
| E4 Regression figures | water_quality_graphs.py | held-out predictions | water_quality_actual_vs_predicted.png |
| E5 Fish data audit | fish_dataset_audit.py | metadata and 2,137 raw images | fish_image_manifest.csv, fish_dataset_audit.txt, missing/corrupt/duplicate reports |
| E6 Feature extraction | fish_feature_extraction.py | validated image manifest and raw images | fish_features.npz (2,137 × 1,812), fish_feature_extraction_execution.txt |
| E7 Specimen-wise CV | fish_classification.py | fish_features.npz | fish_classification_results.csv, fish_cv_folds.csv, fish_cv_image_predictions.csv, fish_cv_specimen_predictions.csv, fish_classification_execution.txt |
| E8 Analysis | fish_analysis.py | saved classification results and predictions | fish_per_class_results.csv, fish_confusion_matrix_values.csv, fish_cv_statistics.csv, performance and confusion plots |
| E9 Dataset figures and exploratory screening | fish_research_figures.py | manifest, raw images, specimen predictions | fish_photo_sources.csv, fish_binary_screening_results.csv, dataset distribution and photograph montage |
| Added evidence check | verify_results.py | existing saved prediction CSVs and NPZ | checks coverage, fold disjointness, saved metrics, binary counts; prints verification summary |

## Evaluation safeguards

- No ID overlap in the regression holdout. GroupKFold uses ID as group.
- No specimen overlap in any fish test fold. All images of a specimen belong to the same fold.
- SVM scaling fitted within the training partition only.
- Saved pooled metrics and fold means are different statistics; see both result tables.
- Binary screen is a post-hoc collapse of four-class decisions, not a clinical diagnosis.
- Original feature extraction time: 736.759 s; classification run: 52.1632 s (15 fits). Times are original wall-clock observations, not portable hardware benchmarks.
- Stored checksum identifies the original workbook. The checksum log's personal machine path was replaced with the filename for sharing.
