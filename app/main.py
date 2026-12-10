import os


import json
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
app = FastAPI(title="Hospital 30-Day Readmission Risk API")

model = joblib.load("artifacts/best_model.joblib")
with open("artifacts/metadata.json") as f:
    meta = json.load(f)
RAW_FEATURES = meta["raw_features"]
THRESHOLD = meta["threshold"]


class EncounterRequest(BaseModel):
    features: dict


@app.get("/health")
def health():
    return {"status": "ok", "threshold": round(THRESHOLD, 4), "n_raw_features": len(RAW_FEATURES)}


@app.post("/predict")
def predict(req: EncounterRequest):
    row = {col: req.features.get(col, None) for col in RAW_FEATURES}
    df = pd.DataFrame([row])
    prob = float(model.predict_proba(df)[0, 1])
    return {
        "readmission_30d_probability": round(prob, 4),
        "high_risk": prob >= THRESHOLD,
        "threshold_used": round(THRESHOLD, 4),
    }