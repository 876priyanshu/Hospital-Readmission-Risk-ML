<div align="center">

# Hospital 30-Day Readmission Risk Prediction

**End-to-end, leak-free clinical risk stratification pipeline, calibration benchmark, and FastAPI scoring service across 101,766 hospital encounters**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Histogram_GBDT-189FDD)](https://xgboost.readthedocs.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Leak--Free_Pipelines-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/Explainability-TreeSHAP-FF6F61)](https://shap.readthedocs.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Dockerized_API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)

[Overview](#1-overview--clinical-problem) · [Architecture](#2-leak-free-ml--scoring-architecture) · [Data & Leakage Audit](#3-data-quality-cohort-filtering--leakage-prevention) · [Benchmarks](#4-empirical-benchmarks--threshold-optimization) · [Quickstart & API](#5-quickstart--api-usage) · [Limitations](#7-limitations--clinical-disclaimer)

</div>

---

> [!IMPORTANT]
> **Headline Result:** Audited **101,766 encounters** across **47 features** (`99,343` valid encounters; `69,990` unique patients; `11.39%` 30-day readmission rate) with **0 patient-level overlap** (`79,473` train vs. `19,870` holdout) via `StratifiedGroupKFold`. Across **6 leak-free pipelines**, `XGBoost (hist)` achieved **0.6723 ± 0.0077 CV ROC-AUC** and **0.0960 Brier score** (`+0.0211` AUC over Logistic Regression, paired Wilcoxon $p = 0.0625$). Optimizing the out-of-fold decision threshold (**0.148** vs. default `0.50`) lifted holdout recall from **1.33% to 39.24%** (`F1 = 0.2710`, `PR-AUC = 0.2140`, `Brier = 0.0968`), deployed with **TreeSHAP** explanations via **FastAPI** and **Docker**.

---

## 1. Overview & Clinical Problem

Predicting early (`<30`-day) inpatient readmission on the **UCI Diabetes 130-US Hospitals** cohort presents two major methodological pitfalls that routinely inflate naive benchmarks:
1. **Patient-Level Data Leakage:** Repeat admissions belonging to the same patient (`patient_nbr`) leak across random train/test splits, allowing models to memorize patient identifiers rather than clinical risk factors.
2. **Severe Class Imbalance (`11.39%` Positive Rate):** Evaluating with a default `0.50` probability cutoff yields **1.33% recall** (`F1 = 0.0258`), missing nearly 99% of high-risk discharges.

This repository provides a reproducible, leak-free machine learning pipeline and containerized scoring API engineered around strict patient-grouped validation, probability calibration, and cost-sensitive decision thresholding.

---

## 2. Leak-Free ML & Scoring Architecture

```mermaid
flowchart LR
    A[UCI Diabetes 130-US Hospitals<br/>101,766 Encounters • 47 Features] --> B[Cohort Filtering & ICD-9 Grouping<br/>99,343 Valid Encounters • 9 Categories]
    B --> C[StratifiedGroupKFold Split<br/>Grouped by patient_nbr • 0 Overlap]
    C --> D[In-Fold Preprocessing Pipeline<br/>Imputation • Encoding • Scaling]
    D --> E[6 Candidate Model Families<br/>5-Fold Patient-Grouped CV]
    E --> F[OOF Threshold Optimization<br/>Cutoff 0.148 • Recall 1.33% → 39.24%]
    F --> G[Dockerized FastAPI Service<br/>/predict • TreeSHAP • Pytest Suite]
```

---

## 3. Data Quality, Cohort Filtering & Leakage Prevention

| Engineering Stage | Audit Finding & Implementation | Impact |
| :--- | :--- | :--- |
| **Missingness Audit** | Audited missingness across all **47** raw clinical and administrative features (`weight`: **96.86%** missing; `max_glu_serum`: **94.75%** missing; `A1Cresult`: **83.28%** missing) | Dropped uninformative sparse identifiers while preserving clinical missingness indicators |
| **Cohort Filtering** | Excluded expired and hospice discharges where 30-day readmission is clinically impossible, yielding **99,343 valid encounters** across **69,990 unique patients** (**11.39%** positive class) | Eliminates post-discharge mortality target leakage |
| **ICD-9 Clinical Grouping** | Mapped **700+ raw ICD-9 diagnosis codes** (`diag_1`, `diag_2`, `diag_3`) into **9 clinical organ-system categories** | Reduces high-cardinality sparsity and stabilizes tree/linear splits |
| **Patient-Grouped Split** | Enforced `StratifiedGroupKFold` grouped strictly by `patient_nbr` (**79,473** training encounters vs. **19,870** held-out encounters) | Guarantees **0 shared patients** across train, CV, and holdout splits |
| **In-Fold Preprocessing** | Fitted all imputers, categorical encoders, and scalers strictly inside training folds via `sklearn.pipeline.Pipeline` | Prevents feature-distribution leakage during cross-validation |

---

## 4. Empirical Benchmarks & Threshold Optimization

### A. 5-Fold Patient-Grouped Cross-Validation Results (`n = 79,473`)

All 6 pipelines were evaluated on identical patient-grouped folds across discrimination (`ROC-AUC`, `PR-AUC`) and probability calibration (`Brier Score`, lower is better):

| Model Architecture | ROC-AUC *(Mean ± SD)* | PR-AUC *(Mean ± SD)* | Brier Score |
| :--- | :---: | :---: | :---: |
| **XGBoost (`hist`)** | **0.6723 ± 0.0077** | **0.2300 ± 0.0079** | **0.0960** |
| **HistGradientBoosting** | 0.6686 ± 0.0086 | 0.2258 ± 0.0079 | 0.0962 |
| **Soft Voting Ensemble** | 0.6669 ± 0.0080 | 0.2253 ± 0.0088 | 0.1106 |
| **Random Forest** | 0.6574 ± 0.0067 | 0.2077 ± 0.0079 | 0.2221 |
| **Neural Net (`MLP`)** | 0.6535 ± 0.0064 | 0.2127 ± 0.0090 | 0.0972 |
| **Logistic Regression** *(Baseline)* | 0.6512 ± 0.0076 | 0.2075 ± 0.0080 | 0.2289 |

* **Statistical Comparison:** Paired Wilcoxon signed-rank test comparing `XGBoost (hist)` against `Logistic Regression` across the 5 patient-grouped folds shows a **+0.0211 ROC-AUC gain** ($p = 0.0625$, the minimum achievable two-sided $p$-value for $n = 5$ paired folds).

### B. Held-Out Test Set & Imbalance-Aware Threshold Tuning (`n = 19,870`)

| Decision Threshold | Holdout Recall | Holdout F1 | Holdout PR-AUC | Holdout Brier Score | Operational Impact |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Default (`0.500`)** | 1.33% | 0.0258 | 0.2140 *(vs. 0.1139 baseline)* | 0.0968 | Misses 98.7% of readmitted patients |
| **OOF-Tuned (`0.148`)** | **39.24%** | **0.2710** | **0.2140** *(vs. 0.1139 baseline)* | **0.0968** | **29.5× lift in readmission capture** with calibrated probabilities |

---

## 5. Quickstart & API Usage

```bash
# 1. Clone repository and set up environment
git clone [https://github.com/876priyanshu/Hospital-Readmission-Risk-ML.git](https://github.com/876priyanshu/Hospital-Readmission-Risk-ML.git)
cd Hospital-Readmission-Risk-ML
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Run automated test suite (verifies 0 patient overlap & API endpoints)
pytest -v

# 3. Launch the FastAPI scoring service locally or via Docker
uvicorn app.main:app --host 0.0.0.0 --port 8000
# Docker: docker build -t readmission-risk-api . && docker run -p 8000:8000 readmission-risk-api
```

* **Interactive Swagger Docs:** `http://localhost:8000/docs`

---

## 6. Repository Structure

```text
Hospital-Readmission-Risk-ML/
├── app/                        # FastAPI scoring service, Pydantic schemas & TreeSHAP explainer
├── src/                        # Cohort cleaning, ICD-9 grouping, leak-free pipelines & OOF tuning
├── tests/                      # Pytest verification for patient-level split integrity & API contracts
├── Dockerfile                  # Production container specification
└── requirements.txt
```

---

## 7. Limitations & Clinical Disclaimer

* **Historical Cohort Shift:** Observational EHR records span **1999–2008** across **130 US hospitals**; modern inpatient discharge protocols, glycemic therapies, and ICD-10 coding practices differ from historical workflows.
* **Outpatient Lab Sparsity & Intended Scope:** High missingness in outpatient lab panels (`A1Cresult` **83.28%** missing) limits outpatient glycemic control granularity; this system is built for methodological research and risk-stratification demonstration rather than clinical deployment.