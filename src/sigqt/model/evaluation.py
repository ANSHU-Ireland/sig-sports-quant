from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, log_loss


def evaluate_predictions(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    p_mkt: np.ndarray | None = None,
    bins: int = 20
) -> Dict[str, any]:
    """Comprehensive evaluation of probability predictions.
    
    Args:
        y_true: Binary outcomes (0/1)
        p_pred: Model predicted probabilities
        p_mkt: Market implied probabilities (optional, for comparison)
        bins: Number of calibration bins
    
    Returns:
        Dict with metrics and calibration data
    """
    results = {
        "n": len(y_true),
        "model": {
            "log_loss": float(log_loss(y_true, p_pred, labels=[0, 1])),
            "brier": float(brier_score_loss(y_true, p_pred)),
        }
    }
    
    # Calibration curve
    prob_true, prob_pred = calibration_curve(y_true, p_pred, n_bins=bins, strategy="quantile")
    results["model"]["calibration"] = {
        "prob_pred": prob_pred.tolist(),
        "prob_true": prob_true.tolist(),
    }
    
    # Market comparison if available
    if p_mkt is not None:
        results["market"] = {
            "log_loss": float(log_loss(y_true, p_mkt, labels=[0, 1])),
            "brier": float(brier_score_loss(y_true, p_mkt)),
        }
        prob_true_mkt, prob_pred_mkt = calibration_curve(y_true, p_mkt, n_bins=bins, strategy="quantile")
        results["market"]["calibration"] = {
            "prob_pred": prob_pred_mkt.tolist(),
            "prob_true": prob_true_mkt.tolist(),
        }
    
    return results


def evaluate_by_time_buckets(
    df: pd.DataFrame,
    p_model_col: str = "p_model_home",
    p_mkt_col: str = "p_mkt_home",
    y_col: str = "home_win",
    time_col: str = "sec_left"
) -> pd.DataFrame:
    """Evaluate model and market calibration by time remaining buckets.
    
    Time buckets (minutes remaining):
    - 48-36, 36-24, 24-12, 12-6, 6-2, 2-0
    
    Returns:
        DataFrame with columns: bucket, n, model_logloss, model_brier, market_logloss, market_brier
    """
    df = df.copy()
    df["time_bucket"] = pd.cut(
        df[time_col] / 60.0,
        bins=[0, 2, 6, 12, 24, 36, 48],
        labels=["0-2", "2-6", "6-12", "12-24", "24-36", "36-48"],
        include_lowest=True
    )
    
    results = []
    for bucket in ["0-2", "2-6", "6-12", "12-24", "24-36", "36-48"]:
        subset = df[df["time_bucket"] == bucket]
        if len(subset) < 10:
            continue
        
        y = subset[y_col].values
        p_model = subset[p_model_col].values
        p_mkt = subset[p_mkt_col].values
        
        results.append({
            "bucket": bucket,
            "n": len(subset),
            "model_logloss": float(log_loss(y, p_model, labels=[0, 1])),
            "model_brier": float(brier_score_loss(y, p_model)),
            "market_logloss": float(log_loss(y, p_mkt, labels=[0, 1])),
            "market_brier": float(brier_score_loss(y, p_mkt)),
        })
    
    return pd.DataFrame(results)


def evaluate_by_odds_buckets(
    df: pd.DataFrame,
    p_model_col: str = "p_model_home",
    p_mkt_col: str = "p_mkt_home",
    y_col: str = "home_win",
    odds_col: str = "home_odds"
) -> pd.DataFrame:
    """Evaluate by odds (implied probability) buckets.
    
    Buckets: heavy favorite, favorite, near-even, underdog, heavy underdog
    """
    df = df.copy()
    df["odds_bucket"] = pd.cut(
        df[p_mkt_col],
        bins=[0, 0.35, 0.45, 0.55, 0.65, 1.0],
        labels=["heavy_dog", "dog", "even", "fav", "heavy_fav"],
        include_lowest=True
    )
    
    results = []
    for bucket in ["heavy_dog", "dog", "even", "fav", "heavy_fav"]:
        subset = df[df["odds_bucket"] == bucket]
        if len(subset) < 10:
            continue
        
        y = subset[y_col].values
        p_model = subset[p_model_col].values
        p_mkt = subset[p_mkt_col].values
        
        results.append({
            "bucket": bucket,
            "n": len(subset),
            "model_logloss": float(log_loss(y, p_model, labels=[0, 1])),
            "model_brier": float(brier_score_loss(y, p_model)),
            "market_logloss": float(log_loss(y, p_mkt, labels=[0, 1])),
            "market_brier": float(brier_score_loss(y, p_mkt)),
        })
    
    return pd.DataFrame(results)
