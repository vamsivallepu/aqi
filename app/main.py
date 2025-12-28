import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import json
import os
from datetime import datetime
from pathlib import Path
from typing import List, Optional


MODEL_DIR = Path("randomforrest_model")

app = FastAPI(title="AQI prediction API")

_model = None
_label_encoder = None
_scaler = None

class PredictRequest(BaseModel):
    city: str = Field(..., description="City name exactly as in training data")
    date: datetime = Field(..., description="ISO datetime, eg 2025-12-20T10:30:00")

    co: float
    no2: float
    so2: float
    o3: float

    pm25: float = Field(..., description="PM2.5 value")
    pm10: float

class PredictResponse(BaseModel):
    aqi : float


def _load_artifacts():
    global _model, _label_encoder, _scaler

    model_path = MODEL_DIR / "rfmodel.joblib"
    label_encoder_path = MODEL_DIR / "rf_labelencoder.joblib"
    scaler_path = MODEL_DIR / "rf_scaler.joblib"

    _model = joblib.load(model_path)
    _label_encoder = joblib.load(label_encoder_path)
    _scaler = joblib.load(scaler_path)

@app.on_event("startup")
def startup():
    _load_artifacts()      

def _encode_city(city: str) -> int:
    classes = list(_label_encoder.classes_)
    if city not in classes:
        raise HTTPException(
            status_code=400,
            detail={
                "error": f"Unknown city {city}",
                "known_cities": classes,
            }
        )
    return int(_label_encoder.transform([city])[0])

def _standardize(req: PredictRequest) -> np.ndarray:
    date = req.date
    features = np.array([
        req.co,
        req.no2,
        req.so2,
        req.o3,
        req.pm25,
        req.pm10,
        date.year,
        date.month,
        date.day,
        date.hour,
        date.weekday(),
        _encode_city(req.city),
    ]).reshape(1, -1)
    
    print(features)
    features = _scaler.transform(features)
    return features

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    x = _standardize(req)

    try:
        prediction = float(_model.predict(x)[0])
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail={
                "error": "Model prediction failed",
                "message": str(e),
            }
        )
    return PredictResponse(aqi=prediction)