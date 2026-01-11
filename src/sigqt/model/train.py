from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from sigqt.model.features import make_features
from sigqt.model.evaluation import evaluate_predictions, evaluate_by_time_buckets, evaluate_by_odds_buckets


def _home_win_label(df: pd.DataFrame) -> pd.Series:
    # Label per game: final home win, then broadcast to all rows of that game.
    finals = df.sort_values(["game_id", "sec_left"], ascending=[True, True]).groupby("game_id").tail(1)
    home_win_by_game = (finals["score_home"].astype(float) > finals["score_away"].astype(float)).astype(int)
    m = dict(zip(finals["game_id"], home_win_by_game))
    return df["game_id"].map(m).astype(int)


def train_and_save(cfg: Dict[str, Any], train_path: Path, holdout_path: Path) -> str:
    train_df = pd.read_parquet(train_path)
    holdout_df = pd.read_parquet(holdout_path)

    if train_df.empty:
        raise ValueError(f"Training dataset is empty: {train_path}")
    if holdout_df.empty:
        raise ValueError(f"Holdout dataset is empty: {holdout_path}")

    y_train = _home_win_label(train_df)
    y_hold = _home_win_label(holdout_df)

    X_train = make_features(train_df)
    X_hold = make_features(holdout_df)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    p_train = model.predict_proba(X_train)[:, 1]
    p_hold = model.predict_proba(X_hold)[:, 1]

    # Add predictions to dataframes for bucketed evaluation
    train_eval = train_df.copy()
    train_eval["p_model_home"] = p_train
    train_eval["home_win"] = y_train.values
    
    holdout_eval = holdout_df.copy()
    holdout_eval["p_model_home"] = p_hold
    holdout_eval["home_win"] = y_hold.values

    # Overall metrics
    metrics = {
        "train": {
            "log_loss": float(log_loss(y_train, p_train, labels=[0, 1])),
            "brier": float(brier_score_loss(y_train, p_train)),
            "auc": float(roc_auc_score(y_train, p_train)),
        },
        "holdout": {
            "log_loss": float(log_loss(y_hold, p_hold, labels=[0, 1])),
            "brier": float(brier_score_loss(y_hold, p_hold)),
            "auc": float(roc_auc_score(y_hold, p_hold)),
        },
    }
    
    # Comprehensive evaluation with market comparison
    p_mkt_hold = holdout_df["p_mkt_home"].values
    eval_full = evaluate_predictions(y_hold.values, p_hold, p_mkt_hold, bins=20)
    metrics["evaluation"] = eval_full
    
    # Time bucket analysis
    time_buckets = evaluate_by_time_buckets(holdout_eval)
    metrics["time_buckets"] = time_buckets.to_dict(orient="records")
    
    # Odds bucket analysis
    odds_buckets = evaluate_by_odds_buckets(holdout_eval)
    metrics["odds_buckets"] = odds_buckets.to_dict(orient="records")

    run_id = datetime.utcnow().strftime("model_%Y%m%d_%H%M%S")
    runs_dir = Path(cfg["paths"]["runs_dir"]) / run_id
    runs_dir.mkdir(parents=True, exist_ok=True)

    # Save sklearn model via joblib (avoid extra dependency: use pickle)
    import pickle

    with (runs_dir / "model.pkl").open("wb") as f:
        pickle.dump(model, f)

    with (runs_dir / "model_features.json").open("w", encoding="utf-8") as f:
        json.dump({"columns": list(X_train.columns)}, f, indent=2)

    with (runs_dir / "train_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    
    # Save bucketed dataframes for reporting
    time_buckets.to_csv(runs_dir / "eval_time_buckets.csv", index=False)
    odds_buckets.to_csv(runs_dir / "eval_odds_buckets.csv", index=False)

    # Update "latest" pointer
    latest = Path(cfg["paths"]["runs_dir"]) / "latest_model.txt"
    latest.write_text(run_id, encoding="utf-8")

    return run_id
