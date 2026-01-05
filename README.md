# Battery Manufacturing Quality Intelligence (Bosch Production Line Proxy)

This repo is a practical, production-minded ML pipeline for high-volume manufacturing quality prediction. It uses the public **Bosch Production Line Performance** dataset as a stand-in for battery cell / factory sensor data: thousands of sparse station signals, heavy class imbalance, and real memory constraints.

What you get:
- A RAM-safe training pipeline (chunked reads + sampling for feature selection)
- Reproducible evaluation (out-of-fold AUC + MCC, threshold selection)
- Experiment tracking (MLflow) and a lightweight model registry on disk
- A FastAPI scoring service and batch inference job
- Optional persistence of scores to Postgres
- CI smoke tests via GitHub Actions

## Quick start (runs on sample data)
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/scripts/train.py --config configs/config.sample.yaml
python src/scripts/serve.py --config configs/config.sample.yaml
```

In another terminal:
```bash
curl -X POST http://127.0.0.1:8000/score \
  -H "Content-Type: application/json" \
  -d '{"rows":[{"Id":1,"L0_S0_D1":82.24,"L0_S1_D30":12.0,"L0_S0_F0":0.12,"L3_S37_F3950":-0.3}]}'
```

## Using the full Bosch dataset
1) Download the competition data from Kaggle and place files under `data/raw/bosch/`:
- `train_numeric.csv`
- `train_date.csv`
- `test_numeric.csv`
- `test_date.csv`
- `sample_submission.csv`

2) Run training:
```bash
python src/scripts/train.py --config configs/config.bosch.yaml
```

3) Run batch inference:
```bash
python src/scripts/batch_infer.py --config configs/config.bosch.yaml --split test
```

## Project layout
```
battery-mfg-quality-intelligence/
  configs/              YAML configs (sample + bosch)
  data/
    sample/             tiny CSVs so the pipeline runs anywhere
    raw/bosch/          place Kaggle files here (not included)
  src/
    mqi/                library code (io, training, api, db, mlflow utils)
    scripts/            CLI entrypoints (train, serve, batch_infer)
  docker/               Dockerfiles
  deploy/aws/           AWS notes (ECR + ECS example artifacts)
  tests/                unit tests + API smoke tests
```

## Notes on “production grade”
This repo is structured like a real service:
- Config-driven runs, so experiments are repeatable
- Separate train and serve entrypoints
- A stable feature list saved with the model (no training/serving skew)
- Optional Postgres sink for predictions (useful for audit + dashboards)
- CI that runs tests on every push

If you want to match a specific company stack, you can swap Postgres for Redshift/Snowflake and run the same batch scoring pattern.

## License
MIT
