#!/usr/bin/env python3
"""Formal SQLite + immutable JSON experiment tracker for Veyra foundation model research."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional
import uuid


class ExperimentTracker:
    """Versioned experiment tracker persisting full provenance to both SQLite and immutable JSON records."""

    def __init__(self, experiment_root: Path = Path("experiments"), db_path: Optional[Path] = None):
        self.root = experiment_root
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path or (self.root / "experiments.sqlite3")
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    architecture_version TEXT NOT NULL,
                    model_config_json TEXT NOT NULL,
                    tokenizer_digest TEXT,
                    dataset_digest TEXT,
                    dataset_version TEXT,
                    optimizer TEXT,
                    learning_rate REAL,
                    scheduler TEXT,
                    training_duration_s REAL,
                    hardware_json TEXT,
                    training_tokens INTEGER,
                    final_loss REAL,
                    best_val_loss REAL,
                    gradient_stats_json TEXT,
                    checkpoint_digest TEXT,
                    best_checkpoint_path TEXT,
                    parent_checkpoint TEXT,
                    random_seed INTEGER,
                    metadata_path TEXT
                )
                """
            )
            conn.commit()

    def log_experiment(
        self,
        dataset_version: str,
        tokenizer_version: str,
        config: dict,
        hardware: dict,
        final_loss: Optional[float],
        best_checkpoint_path: Optional[str] = None,
        best_val_loss: Optional[float] = None,
        steps: int = 0,
        tokens_seen: int = 0,
        optimizer_steps: int = 0,
        wall_time_s: float = 0.0,
        evaluation_result_path: Optional[str] = None,
        *,
        architecture_version: Optional[str] = None,
        tokenizer_digest: Optional[str] = None,
        dataset_digest: Optional[str] = None,
        optimizer_name: str = "AdamW",
        learning_rate: float = 0.0,
        scheduler_name: str = "warmup_cosine",
        gradient_statistics: Optional[Dict[str, Any]] = None,
        checkpoint_digest: Optional[str] = None,
        parent_checkpoint: Optional[str] = None,
        seed: int = 42,
    ) -> Path:
        now = datetime.now(timezone.utc)
        exp_id = f"{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        exp_dir = self.root / exp_id
        exp_dir.mkdir(parents=True, exist_ok=False)

        arch_ver = architecture_version or str(config.get("architecture_version", "veyra-004"))
        grad_stats = gradient_statistics or {}
        metadata = {
            "experiment_id": exp_id,
            "timestamp": now.isoformat(),
            "architecture_version": arch_ver,
            "model_config": config,
            "tokenizer_version": tokenizer_version,
            "tokenizer_digest": tokenizer_digest,
            "dataset_version": dataset_version,
            "dataset_digest": dataset_digest,
            "optimizer": optimizer_name,
            "learning_rate": learning_rate,
            "scheduler": scheduler_name,
            "training_steps": steps,
            "optimizer_steps": optimizer_steps,
            "training_tokens": tokens_seen,
            "tokens_seen": tokens_seen,
            "training_duration_s": wall_time_s,
            "wall_time_s": wall_time_s,
            "hardware": hardware,
            "final_loss": final_loss,
            "best_val_loss": best_val_loss,
            "gradient_statistics": grad_stats,
            "checkpoint_digest": checkpoint_digest,
            "best_checkpoint_path": best_checkpoint_path,
            "parent_checkpoint": parent_checkpoint,
            "random_seed": seed,
            "evaluation_result_path": evaluation_result_path,
        }
        meta_path = exp_dir / "metadata.json"
        with meta_path.open("x", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False, sort_keys=True)
            f.write("\n")

        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute(
                """
                INSERT INTO experiments VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    exp_id,
                    metadata["timestamp"],
                    arch_ver,
                    json.dumps(config, sort_keys=True),
                    tokenizer_digest,
                    dataset_digest,
                    dataset_version,
                    optimizer_name,
                    learning_rate,
                    scheduler_name,
                    wall_time_s,
                    json.dumps(hardware, sort_keys=True, default=str),
                    tokens_seen,
                    final_loss,
                    best_val_loss,
                    json.dumps(grad_stats, sort_keys=True, default=str),
                    checkpoint_digest,
                    best_checkpoint_path,
                    parent_checkpoint,
                    seed,
                    meta_path.as_posix(),
                ),
            )
            conn.commit()
        return meta_path

    def list_experiments(self, limit: int = 50) -> List[Dict[str, Any]]:
        if not self.db_path.is_file():
            return []
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM experiments ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["model_config"] = json.loads(item.pop("model_config_json") or "{}")
            item["hardware"] = json.loads(item.pop("hardware_json") or "{}")
            item["gradient_statistics"] = json.loads(item.pop("gradient_stats_json") or "{}")
            out.append(item)
        return out
