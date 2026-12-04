from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field


project_folder = Path(__file__).resolve().parent.parent
model_file = project_folder / "models" / "dropout_model.pkl"

model = joblib.load(model_file)

app = FastAPI(
    title="Clinical Trial Dropout Predictor",
    version="1.0.0",
)


class PatientInput(BaseModel):
    age: int = Field(ge=18, le=100)
    treatment_group: Literal["Drug", "Placebo"]
    distance_km: float = Field(ge=0)
    missed_visits: int = Field(ge=0)
    adverse_events: int = Field(ge=0)


@app.get("/")
def home():
    return {"message": "Clinical dropout prediction API is running"}


@app.post("/predict")
def predict_dropout(patient: PatientInput):
    treatment_number = 1 if patient.treatment_group == "Drug" else 0

    features = pd.DataFrame(
        [
            {
                "age": patient.age,
                "treatment_group": treatment_number,
                "distance_km": patient.distance_km,
                "missed_visits": patient.missed_visits,
                "adverse_events": patient.adverse_events,
            }
        ]
    )

    prediction = int(model.predict(features)[0])
    probability = float(model.predict_proba(features)[0][1])

    return {
        "prediction": prediction,
        "dropout_probability": round(probability, 4),
        "prediction_label": (
            "May drop out" if prediction == 1 else "May remain"
        ),
    }