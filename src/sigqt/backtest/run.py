from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import pandas as pd


def _resolve_model_run(cfg: Dict[str, Any], model_run_id: str) -> str:
    runs_dir = Path(cfg["paths"]["runs_dir"])
    if model_run_id != "latest":
        return model_run_id
    p = runs_dir / "latest_model.txt"
    if not p.exists():
        raise ValueError("No latest model found. Run train-model first.")
    return p.read_text(encoding="utf-8").strip()


def run_backtest(
    cfg: Dict[str, Any],
    aligned_path: Path,
    model_run_id: str,
    threshold: float,
    slippage: float,
    commission: float,
) -> str:
    from sigqt.backtest.engine import simulate_moneyline_backtest
    from sigqt.backtest.sensitivity import analyze_time_buckets, analyze_odds_buckets

    df = pd.read_parquet(aligned_path)
    if df.empty:
        raise ValueError(f"Aligned dataset is empty: {aligned_path}")

    resolved_model = _resolve_model_run(cfg, model_run_id)
    runs_dir = Path(cfg["paths"]["runs_dir"])
    model_dir = runs_dir / resolved_model

    import pickle

    model = pickle.loads((model_dir / "model.pkl").read_bytes())
    import json as _json

    cols = _json.loads((model_dir / "model_features.json").read_text(encoding="utf-8"))["columns"]

    from sigqt.model.features import make_features

    X = make_features(df)[cols]
    df = df.copy()
    df["p_model_home"] = model.predict_proba(X)[:, 1]

    bt_cfg = cfg["backtest"]
    stake_cfg = bt_cfg["stake"]
    risk_cfg = bt_cfg["risk"]
    filt_cfg = bt_cfg["filters"]

    out = simulate_moneyline_backtest(
        df,
        threshold=threshold,
        slippage=slippage,
        commission=commission,
        throttle_seconds=int(bt_cfg["throttle_seconds"]),
        bankroll_start=float(stake_cfg["bankroll_start"]),
        kelly_mult=float(stake_cfg["kelly_mult"]),
        max_fraction=float(stake_cfg["max_fraction"]),
        max_per_game_fraction=float(stake_cfg["max_per_game_fraction"]),
        min_sec_left=float(filt_cfg["min_sec_left"]),
        max_sec_left=float(filt_cfg["max_sec_left"]),
        min_odds=float(filt_cfg["min_odds"]),
        max_odds=float(filt_cfg["max_odds"]),
        stop_trade_final_seconds=float(risk_cfg["stop_trade_final_seconds"]),
    )

    run_id = datetime.utcnow().strftime("bt_%Y%m%d_%H%M%S")
    run_dir = Path(cfg["paths"]["runs_dir"]) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    out["trades"].to_parquet(run_dir / "trades.parquet", index=False)
    out["equity"].to_parquet(run_dir / "equity.parquet", index=False)
    
    # Bucketed PnL analysis
    time_bucket_pnl = analyze_time_buckets(out["trades"])
    odds_bucket_pnl = analyze_odds_buckets(out["trades"])
    
    time_bucket_pnl.to_csv(run_dir / "pnl_time_buckets.csv", index=False)
    odds_bucket_pnl.to_csv(run_dir / "pnl_odds_buckets.csv", index=False)

    summary = {
        **out["summary"],
        "threshold": threshold,
        "slippage": slippage,
        "commission": commission,
        "model_run_id": resolved_model,
        "aligned_path": str(aligned_path),
        "time_bucket_pnl": time_bucket_pnl.to_dict(orient="records") if not time_bucket_pnl.empty else [],
        "odds_bucket_pnl": odds_bucket_pnl.to_dict(orient="records") if not odds_bucket_pnl.empty else [],
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Update latest pointer
    (Path(cfg["paths"]["runs_dir"]) / "latest_bt.txt").write_text(run_id, encoding="utf-8")

    return run_id
