from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from .db import PredictionRow, get_engine, init_db, write_predictions
from .registry import load_latest_model


class ScoreRequest(BaseModel):
    rows: List[Dict[str, Any]] = Field(..., description="List of feature dicts. Include Id if available.")


class ScoreRow(BaseModel):
    row_id: int
    score: float
    label: int


class ScoreResponse(BaseModel):
    model_version: str
    threshold: float
    results: List[ScoreRow]


def create_app(models_dir: Path, db_url: Optional[str] = None) -> FastAPI:
    app = FastAPI(title="Battery Manufacturing Quality Intelligence", version="1.0")

    artifact = load_latest_model(models_dir)
    model = joblib.load(artifact.model_path)

    features = json.loads(Path(artifact.features_path).read_text(encoding="utf-8"))
    metadata = json.loads(Path(artifact.metadata_path).read_text(encoding="utf-8"))
    threshold = float(metadata.get("threshold", 0.5))
    model_version = artifact.version

    engine = None
    if db_url:
        engine = get_engine(db_url)
        init_db(engine)

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {"status": "ok", "model_version": model_version}

    @app.post("/score", response_model=ScoreResponse)
    def score(req: ScoreRequest) -> ScoreResponse:
        if not req.rows:
            return ScoreResponse(model_version=model_version, threshold=threshold, results=[])

        df = pd.DataFrame(req.rows)

        # Row id handling
        if "Id" in df.columns:
            row_ids = df["Id"].fillna(-1).astype(int).tolist()
        else:
            row_ids = list(range(1, len(df) + 1))

        # Align to expected features (excluding Id for model input)
        expected = [c for c in features if c != "Id"]
        for c in expected:
            if c not in df.columns:
                df[c] = np.nan

        X = df[expected].apply(pd.to_numeric, errors="coerce").astype(np.float32)
        probs = model.predict_proba(X)[:, 1]
        labels = (probs >= threshold).astype(int)

        out_rows = [
            ScoreRow(row_id=int(rid), score=float(p), label=int(l))
            for rid, p, l in zip(row_ids, probs, labels)
        ]

        if engine is not None:
            to_write = [PredictionRow(row_id=r.row_id, score=r.score, label=r.label) for r in out_rows]
            write_predictions(engine, to_write, model_version=model_version)

        return ScoreResponse(model_version=model_version, threshold=threshold, results=out_rows)

    return app
