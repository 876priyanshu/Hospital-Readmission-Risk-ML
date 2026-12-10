# Hospital 30-Day Readmission Risk Prediction

End-to-end, leak-free machine learning pipeline and FastAPI scoring service predicting 30-day hospital readmission risk across **101,766 encounters** (UCI Diabetes 130-US Hospitals dataset).

## Key Engineering & Data Science Decisions
- **Data Quality & Cohort Filtering:** Audited missingness across 47 clinical/administrative features (`weight` 96.86% missing, `max_glu_serum` 94.75% missing), grouped 700+ raw ICD-9 diagnosis codes into 9 clinical categories, and excluded expired/hospice discharges (`99,343` valid encounters across `69,990` unique patients; `11.39%` positive class).
- **Zero Patient-Level Leakage:** Enforced `StratifiedGroupKFold` grouped by `patient_nbr` (`0` patient overlap between train `79,473` and holdout `19,870`), with all imputation, scaling, and encoding fitted strictly inside training folds.
- **Imbalance-Aware Thresholding & Calibration:** At the default `0.50` threshold, severe class imbalance (`11.39%`) yielded `1.33%` recall (`F1 = 0.0258`). Optimizing the decision threshold (`0.148`) on out-of-fold predictions raised holdout recall to `39.24%` (`F1 = 0.2710`, `PR-AUC = 0.2140` vs `0.1139` baseline) while maintaining strong probability calibration (`Brier = 0.0968`).

## 5-Fold Patient-Grouped Cross-Validation Results (`n = 79,473`)
| Model | ROC-AUC (Mean ± SD) | PR-AUC (Mean ± SD) | Brier Score |
| :--- | :---: | :---: | :---: |
| **XGBoost (`hist`)** | **0.6723 ± 0.0077** | **0.2300 ± 0.0079** | **0.0960** |
| HistGradientBoosting | 0.6686 ± 0.0086 | 0.2258 ± 0.0079 | 0.0962 |
| Soft Voting Ensemble | 0.6669 ± 0.0080 | 0.2253 ± 0.0088 | 0.1106 |
| Random Forest | 0.6574 ± 0.0067 | 0.2077 ± 0.0079 | 0.2221 |
| Neural Net (MLP) | 0.6535 ± 0.0064 | 0.2127 ± 0.0090 | 0.0972 |
| Logistic Regression | 0.6512 ± 0.0076 | 0.2075 ± 0.0080 | 0.2289 |

*(Paired Wilcoxon signed-rank test vs Logistic Regression across 5 patient-grouped folds: +0.0211 ROC-AUC gain, $p = 0.0625$, minimum achievable two-sided p-value for $n = 5$.)*

## Limitations
- Observational EHR records from 1999–2008 across 130 US hospitals; discharge protocols and coding practices differ from modern clinical workflows.
- High missingness in outpatient lab panels (`A1Cresult` 83.28%) limits glycemic control granularity; built for research and risk-stratification demonstration rather than clinical deployment.