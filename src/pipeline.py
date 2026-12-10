import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline


def map_icd9(code):
    """Group raw ICD-9 diagnosis codes into 9 clinical categories."""
    if pd.isna(code):
        return "Missing"
    s = str(code).strip()
    if s.startswith(("V", "E")):
        return "External_Supp"
    try:
        val = float(s)
    except ValueError:
        return "Other"
    if 390 <= val <= 459 or val == 785:
        return "Circulatory"
    if 460 <= val <= 519 or val == 786:
        return "Respiratory"
    if 520 <= val <= 579 or val == 787:
        return "Digestive"
    if 250 <= val < 251:
        return "Diabetes"
    if 800 <= val <= 999:
        return "Injury"
    if 710 <= val <= 739:
        return "Musculoskeletal"
    if 580 <= val <= 629 or val == 788:
        return "Genitourinary"
    if 140 <= val <= 239:
        return "Neoplasms"
    return "Other"


class ClinicalFeatureEngineer(BaseEstimator, TransformerMixin):
    """Leak-free domain feature engineering for hospital encounter data."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()
        drop_cols = ["weight", "payer_code", "examide", "citoglipton"]
        df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

        for col in ["diag_1", "diag_2", "diag_3"]:
            if col in df.columns:
                df[col] = df[col].apply(map_icd9)

        util_cols = ["number_outpatient", "number_emergency", "number_inpatient"]
        if all(c in df.columns for c in util_cols):
            df["total_prior_visits"] = (
                df["number_outpatient"] + df["number_emergency"] + df["number_inpatient"]
            )
            df["has_prior_inpatient"] = (df["number_inpatient"] > 0).astype(int)

        if "age" in df.columns:
            age_map = {f"[{i}-{i+10})": i + 5 for i in range(0, 100, 10)}
            df["age_num"] = df["age"].map(age_map).fillna(55)
            df = df.drop(columns=["age"])

        return df


def build_preprocessor(X_sample):
    """Build leak-free ColumnTransformer for mixed numeric & categorical features."""
    X_eng = ClinicalFeatureEngineer().transform(X_sample)
    num_cols = X_eng.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_eng.select_dtypes(exclude=[np.number]).columns.tolist()

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])


def make_pipe(clf, X_sample):
    return Pipeline([
        ("fe", ClinicalFeatureEngineer()),
        ("prep", build_preprocessor(X_sample)),
        ("clf", clf),
    ])