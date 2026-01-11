from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import pandas as pd
from tqdm import tqdm

from sigqt.backtest.engine import simulate_moneyline_backtest


@dataclass
class SweepParams:
    threshold: List[float]
    slippage: List[float]
    commission: List[float]


def run_sensitivity_sweep(
    df: pd.DataFrame,
    base_cfg: Dict[str, Any],
    sweep: SweepParams,
) -> pd.DataFrame:
    """Run backtest sensitivity sweep across threshold/slippage/commission.
    
    Returns:
        DataFrame with columns: threshold, slippage, commission, pnl, sharpe, n_trades, avg_edge
    """
    results = []
    
    total = len(sweep.threshold) * len(sweep.slippage) * len(sweep.commission)
    pbar = tqdm(total=total, desc="Sensitivity sweep")
    
    for thresh in sweep.threshold:
        for slip in sweep.slippage:
            for comm in sweep.commission:
                out = simulate_moneyline_backtest(
                    df=df,
                    threshold=thresh,
                    slippage=slip,
                    commission=comm,
                    throttle_seconds=base_cfg["throttle_seconds"],
                    bankroll_start=base_cfg["bankroll_start"],
                    kelly_mult=base_cfg["kelly_mult"],
                    max_fraction=base_cfg["max_fraction"],
                    max_per_game_fraction=base_cfg["max_per_game_fraction"],
                    min_sec_left=base_cfg["min_sec_left"],
                    max_sec_left=base_cfg["max_sec_left"],
                    min_odds=base_cfg["min_odds"],
                    max_odds=base_cfg["max_odds"],
                    stop_trade_final_seconds=base_cfg["stop_trade_final_seconds"],
                )
                
                summary = out["summary"]
                pnl = summary["pnl"]
                n = summary["n_trades"]
                
                # Compute Sharpe from trade PnL series
                sharpe = 0.0
                if not out["trades"].empty and len(out["trades"]) > 1:
                    trade_returns = out["trades"]["pnl"].values
                    if trade_returns.std() > 0:
                        sharpe = trade_returns.mean() / trade_returns.std() * (n ** 0.5)
                
                results.append({
                    "threshold": thresh,
                    "slippage": slip,
                    "commission": comm,
                    "pnl": pnl,
                    "sharpe": sharpe,
                    "n_trades": n,
                    "avg_edge": summary["avg_edge"],
                })
                
                pbar.update(1)
    
    pbar.close()
    return pd.DataFrame(results)


def analyze_time_buckets(trades_df: pd.DataFrame) -> pd.DataFrame:
    """Analyze PnL by time-remaining buckets."""
    if trades_df.empty:
        return pd.DataFrame()
    
    trades_df = trades_df.copy()
    trades_df["time_bucket"] = pd.cut(
        trades_df["sec_left"] / 60.0,
        bins=[0, 2, 6, 12, 24, 36, 48],
        labels=["0-2", "2-6", "6-12", "12-24", "24-36", "36-48"],
        include_lowest=True
    )
    
    results = []
    for bucket in ["0-2", "2-6", "6-12", "12-24", "24-36", "36-48"]:
        subset = trades_df[trades_df["time_bucket"] == bucket]
        if len(subset) == 0:
            continue
        
        results.append({
            "bucket": bucket,
            "n_trades": len(subset),
            "total_pnl": subset["pnl"].sum(),
            "avg_pnl": subset["pnl"].mean(),
            "win_rate": (subset["pnl"] > 0).mean(),
            "avg_edge": subset["edge"].mean(),
        })
    
    return pd.DataFrame(results)


def analyze_odds_buckets(trades_df: pd.DataFrame) -> pd.DataFrame:
    """Analyze PnL by odds buckets."""
    if trades_df.empty:
        return pd.DataFrame()
    
    trades_df = trades_df.copy()
    trades_df["odds_bucket"] = pd.cut(
        trades_df["odds"],
        bins=[1.0, 1.5, 2.0, 3.0, 5.0, 20.0],
        labels=["1.0-1.5", "1.5-2.0", "2.0-3.0", "3.0-5.0", "5.0+"],
        include_lowest=True
    )
    
    results = []
    for bucket in ["1.0-1.5", "1.5-2.0", "2.0-3.0", "3.0-5.0", "5.0+"]:
        subset = trades_df[trades_df["odds_bucket"] == bucket]
        if len(subset) == 0:
            continue
        
        results.append({
            "bucket": bucket,
            "n_trades": len(subset),
            "total_pnl": subset["pnl"].sum(),
            "avg_pnl": subset["pnl"].mean(),
            "win_rate": (subset["pnl"] > 0).mean(),
            "avg_edge": subset["edge"].mean(),
        })
    
    return pd.DataFrame(results)
