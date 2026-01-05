from __future__ import annotations

import sys
from pathlib import Path as _Path
sys.path.append(str(_Path(__file__).resolve().parents[1]))


import argparse
import os
from pathlib import Path

import uvicorn

from mqi.api import create_app
from mqi.config import load_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to YAML config")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    cfg = load_config(args.config).raw
    models_dir = Path(cfg["paths"]["models_dir"])
    db_url = os.getenv("PREDICTIONS_DB_URL")  # optional

    app = create_app(models_dir=models_dir, db_url=db_url)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
