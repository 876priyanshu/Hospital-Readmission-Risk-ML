import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin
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
        # Drop >90% missing or near-constant columns if present
        drop_cols = ["weight", "payer_code", "examide", "citoglipton"]
        df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

        # Group ICD-9 codes
        for col in ["diag_1", "diag_2", "diag_3"]:
            if col in df.columns:
                df[col] = df[col].apply(map_icd9)

        # Service utilization composite feature
        util_cols = ["number_outpatient", "number_emergency", "number_inpatient"]
        if all(c in df.columns for c in util_cols):
            df["total_prior_visits"] = (
                df["number_outpatient"] + df["number_emergency"] + df["number_inpatient"]
            )
            df["has_prior_inpatient"] = (df["number_inpatient"] > 0).astype(int)

        # Convert age bracket '[70-80)' -> midpoint 75
        if "age" in df.columns:
            age_map = {f"[{i}-{i+10})": i + 5 for i in range(0, 100, 10)}
            df["age_num"] = df["age"].map(age_map).fillna(55)
            df = df.drop(columns=["age"])

        return df


class PyTorchMLPClassifier(BaseEstimator, ClassifierMixin):
    """Fast scikit-learn compatible PyTorch MLP for large tabular datasets."""
    def __init__(self, hidden_dim=64, lr=1e-3, epochs=12, batch_size=512, dropout=0.2, random_state=42):
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.dropout = dropout
        self.random_state = random_state

    def fit(self, X, y):
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        self.classes_ = np.array([0, 1])

        X_arr = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
        X_t = torch.tensor(X_arr, dtype=torch.float32)
        y_t = torch.tensor(np.asarray(y, dtype=np.float32)).unsqueeze(1)

        pos_weight = torch.tensor([(len(y_t) - y_t.sum()) / (y_t.sum() + 1e-6)])
        self.model_ = nn.Sequential(
            nn.Linear(X_t.shape[1], self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(self.hidden_dim // 2, 1),
        )
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr, weight_decay=1e-4)

        self.model_.train()
        n = len(X_t)
        for _ in range(self.epochs):
            perm = torch.randperm(n)
            for i in range(0, n, self.batch_size):
                idx = perm[i : i + self.batch_size]
                optimizer.zero_grad()
                loss = criterion(self.model_(X_t[idx]), y_t[idx])
                loss.backward()
                optimizer.step()
        return self

    def predict_proba(self, X):
        self.model_.eval()
        X_arr = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
        with torch.no_grad():
            probs = torch.sigmoid(self.model_(torch.tensor(X_arr, dtype=torch.float32))).squeeze(1).numpy()
        return np.column_stack([1.0 - probs, probs])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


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