from pathlib import Path

from fastapi.testclient import TestClient

from mqi.api import create_app
from mqi.training import train_end_to_end


def _ensure_model(tmp_path: Path) -> Path:
    # Train on sample data quickly if no model exists.
    models_dir = tmp_path / "models"
    artifacts_dir = tmp_path / "artifacts"
    date_csv = Path("data/sample/train_date_sample.csv")
    num_csv = Path("data/sample/train_numeric_sample.csv")

    train_end_to_end(
        date_csv=date_csv,
        numeric_csv=num_csv,
        artifacts_dir=artifacts_dir,
        models_dir=models_dir,
        mlflow_tracking_uri="file:" + str(tmp_path / "mlruns"),
        experiment_name="test-exp",
        run_name="test-run",
        training_cfg={
            "chunksize": 2000,
            "sample_frac_for_fs": 0.5,
            "importance_threshold": 0.01,
            "cv_folds": 3,
            "random_state": 42,
        },
        model_cfg={
            "type": "xgboost",
            "params": {
                "n_estimators": 50,
                "max_depth": 3,
                "learning_rate": 0.1,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
                "tree_method": "hist",
                "eval_metric": "auc",
            },
        },
    )
    return models_dir


def test_score_endpoint(tmp_path):
    models_dir = _ensure_model(tmp_path)
    app = create_app(models_dir=models_dir, db_url=None)
    client = TestClient(app)

    payload = {
        "rows": [
            {"Id": 1, "L0_S0_D1": 80.0, "L0_S1_D30": 10.0, "L0_S0_F0": 0.1, "L3_S37_F3950": -0.2, "L3_S37_F3951": 0.0}
        ]
    }
    r = client.post("/score", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert "results" in body and len(body["results"]) == 1
    assert 0.0 <= body["results"][0]["score"] <= 1.0
