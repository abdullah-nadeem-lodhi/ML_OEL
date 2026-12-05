"""FastAPI application for ML pipeline serving."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import numpy as np
from typing import List, Dict, Any
from src.ml_pipeline import MLPipeline

app = FastAPI(title="ML Predictive Analytics API")

# Initialize pipeline
pipeline = MLPipeline()
# Assuming models were trained and pipeline is loaded or trained here
# For API, we'll assume a pre-trained pipeline or train on start (too slow)
# Better: load from saved artifacts if available
try:
    pipeline = MLPipeline.load_pipeline("models/ml_pipeline.joblib")
except Exception:
    # Train on startup for demonstration, but slow
    pipeline.run_all_pipelines(generate_viz=False)
    pipeline.save_pipeline("models/ml_pipeline.joblib")


class PredictionRequest(BaseModel):
    dataset_name: str
    features: List[Dict[str, Any]]


class PredictionResponse(BaseModel):
    dataset_name: str
    predictions: List[float]


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/datasets")
async def get_datasets():
    return {"datasets": list(pipeline.results.keys())}


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    if request.dataset_name not in pipeline.results:
        raise HTTPException(status_code=404, detail="Dataset not found")

    try:
        df = pd.DataFrame(request.features)
        predictions = pipeline.predict(request.dataset_name, df)
        return {
            "dataset_name": request.dataset_name,
            "predictions": predictions.tolist()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
