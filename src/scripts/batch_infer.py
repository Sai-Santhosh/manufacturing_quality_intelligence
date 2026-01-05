from __future__ import annotations

import sys
from pathlib import Path as _Path
sys.path.append(str(_Path(__file__).resolve().parents[1]))


import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from mqi.config import load_config
from mqi.db import PredictionRow, get_engine, init_db, write_predictions
from mqi.io import load_test_matrix
from mqi.registry import load_latest_model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", choices=["test"], default="test")
    ap.add_argument("--out", default="artifacts/submission.csv")
    args = ap.parse_args()

    cfg = load_config(args.config).raw
    paths = cfg["paths"]
    models_dir = Path(paths["models_dir"])

    artifact = load_latest_model(models_dir)
    model = joblib.load(artifact.model_path)
    features = json.loads(Path(artifact.features_path).read_text(encoding="utf-8"))
    metadata = json.loads(Path(artifact.metadata_path).read_text(encoding="utf-8"))
    threshold = float(metadata.get("threshold", 0.5))

    # Infer which columns are date vs numeric based on presence in the provided CSVs
    # For simplicity, we expect config.bosch.yaml when using real data.
    raw_dir = Path(cfg["paths"].get("raw_bosch_dir", "data/raw/bosch"))
    test_date = raw_dir / "test_date.csv"
    test_numeric = raw_dir / "test_numeric.csv"

    date_feats = [c for c in features if c != "Id" and "_D" in c]
    num_feats = [c for c in features if c != "Id" and "_D" not in c]

    X = load_test_matrix(test_date, test_numeric, date_feats, num_feats)
    probs = model.predict_proba(X)[:, 1].astype(np.float32)
    labels = (probs >= threshold).astype(int)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sub = pd.DataFrame({"Id": X.index.astype(int), "Response": probs})
    sub.to_csv(out_path, index=False)
    print(f"Wrote submission file: {out_path}")

    db_url = os.getenv("PREDICTIONS_DB_URL")
    if db_url:
        engine = get_engine(db_url)
        init_db(engine)
        rows = [PredictionRow(row_id=int(i), score=float(s), label=int(l)) for i, s, l in zip(X.index, probs, labels)]
        n = write_predictions(engine, rows, model_version=artifact.version)
        print(f"Inserted {n} prediction rows into Postgres")


if __name__ == "__main__":
    main()
