from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable, Optional

from sqlalchemy import Column, DateTime, Float, Integer, MetaData, String, Table, create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.sql import insert


metadata = MetaData()

predictions_table = Table(
    "predictions",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("row_id", Integer, nullable=False),
    Column("score", Float, nullable=False),
    Column("label", Integer, nullable=False),
    Column("model_version", String(64), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
)


@dataclass(frozen=True)
class PredictionRow:
    row_id: int
    score: float
    label: int


def get_engine(db_url: str) -> Engine:
    return create_engine(db_url, pool_pre_ping=True)


def init_db(engine: Engine) -> None:
    metadata.create_all(engine)


def write_predictions(
    engine: Engine,
    rows: Iterable[PredictionRow],
    model_version: str,
) -> int:
    now = datetime.now(timezone.utc)
    payload = [
        {
            "row_id": int(r.row_id),
            "score": float(r.score),
            "label": int(r.label),
            "model_version": str(model_version),
            "created_at": now,
        }
        for r in rows
    ]
    if not payload:
        return 0

    with engine.begin() as conn:
        conn.execute(insert(predictions_table), payload)
    return len(payload)
