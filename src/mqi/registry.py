from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib


@dataclass(frozen=True)
class ModelArtifact:
    model_path: Path
    features_path: Path
    metadata_path: Path
    version: str


def _version_stamp() -> str:
    # Example: 20260105_143012
    return time.strftime("%Y%m%d_%H%M%S")


def save_model_artifacts(
    model: Any,
    selected_features: List[str],
    metadata: Dict[str, Any],
    models_dir: Path,
) -> ModelArtifact:
    models_dir.mkdir(parents=True, exist_ok=True)

    version = _version_stamp()
    out_dir = models_dir / version
    out_dir.mkdir(parents=True, exist_ok=True)

    model_path = out_dir / "model.joblib"
    features_path = out_dir / "features.json"
    metadata_path = out_dir / "metadata.json"

    joblib.dump(model, model_path)
    features_path.write_text(json.dumps(selected_features, indent=2), encoding="utf-8")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return ModelArtifact(
        model_path=model_path,
        features_path=features_path,
        metadata_path=metadata_path,
        version=version,
    )


def load_latest_model(models_dir: Path) -> ModelArtifact:
    models_dir = Path(models_dir)
    if not models_dir.exists():
        raise FileNotFoundError(f"Models directory not found: {models_dir}")

    versions = sorted([p for p in models_dir.iterdir() if p.is_dir()], reverse=True)
    if not versions:
        raise FileNotFoundError(f"No models found in {models_dir}")

    out_dir = versions[0]
    return ModelArtifact(
        model_path=out_dir / "model.joblib",
        features_path=out_dir / "features.json",
        metadata_path=out_dir / "metadata.json",
        version=out_dir.name,
    )
