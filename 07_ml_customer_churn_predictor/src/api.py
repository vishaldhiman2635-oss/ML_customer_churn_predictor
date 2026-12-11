from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="TelcoGuard Churn API")
MODEL_PATH = Path("models/churn_pipeline.joblib")


class CustomerFeatures(BaseModel):
    tenure: int
    monthly_charges: float
    total_charges: float
    contract: str
    internet_service: str
    support_tickets: int
    paperless_billing: str


@app.post("/predict")
def predict_churn(payload: CustomerFeatures):
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail="Model not trained yet. Run src/train.py first.")
    model = joblib.load(MODEL_PATH)
    df = pd.DataFrame([payload.model_dump()])
    prob = float(model.predict_proba(df)[0, 1])
    return {"churn_probability": round(prob, 4), "high_risk": prob >= 0.5}
