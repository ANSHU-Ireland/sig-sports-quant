from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass
class Trade:
    game_id: str
    sec_left: float
    side: str  # 'home'
    odds: float
    stake: float
    p_model: float
    p_mkt: float
    edge: float
    ev: float
    pnl: float


def fractional_kelly_fraction(p: float, odds: float) -> float:
    b = odds - 1.0
    if b <= 0:
        return 0.0
    f = (p * (b + 1.0) - 1.0) / b
    return float(max(0.0, f))


def simulate_moneyline_backtest(
    df: pd.DataFrame,
    threshold: float,
    slippage: float,
    commission: float,
    throttle_seconds: int,
    bankroll_start: float,
    kelly_mult: float,
    max_fraction: float,
    max_per_game_fraction: float,
    min_sec_left: float,
    max_sec_left: float,
    min_odds: float,
    max_odds: float,
    stop_trade_final_seconds: float,
) -> Dict[str, object]:
    if df.empty:
        return {"trades": pd.DataFrame(), "equity": pd.DataFrame(), "summary": {"n": 0}}

    df = df.sort_values(["game_id", "sec_left"], ascending=[True, False]).copy()

    bankroll = bankroll_start
    trades: List[Trade] = []

    # Determine game outcomes (settlement)
    finals = df.sort_values(["game_id", "sec_left"], ascending=[True, True]).groupby("game_id").tail(1)
    home_win = (finals["score_home"].astype(float) > finals["score_away"].astype(float)).astype(int)
    home_win_map = dict(zip(finals["game_id"], home_win))

    last_trade_time_by_game: Dict[str, float] = {}
    staked_by_game: Dict[str, float] = {}

    equity_rows = []

    for row in df.itertuples(index=False):
        game_id = getattr(row, "game_id")
        sec_left = float(getattr(row, "sec_left"))
        if sec_left < stop_trade_final_seconds:
            continue
        if not (min_sec_left <= sec_left <= max_sec_left):
            continue

        odds = float(getattr(row, "home_odds"))
        if not (min_odds <= odds <= max_odds):
            continue

        p_mkt = float(getattr(row, "p_mkt_home"))
        p_model = float(getattr(row, "p_model_home"))
        edge = p_model - p_mkt

        if abs(edge) < threshold:
            continue

        # throttle per game
        last = last_trade_time_by_game.get(game_id)
        if last is not None and (last - sec_left) < throttle_seconds:
            continue

        # Apply slippage against us
        odds_fill = max(1.0001, odds * (1.0 - slippage))

        f_star = fractional_kelly_fraction(p=p_model, odds=odds_fill)
        stake = bankroll * min(max_fraction, kelly_mult * f_star)

        # cap per game
        used = staked_by_game.get(game_id, 0.0)
        cap = bankroll * max_per_game_fraction
        stake = max(0.0, min(stake, cap - used))

        if stake <= 0:
            continue

        # Expected value at entry (decimal odds): EV = stake*(p*(odds-1) - (1-p))
        ev = stake * (p_model * (odds_fill - 1.0) - (1.0 - p_model))

        # Settlement at game end
        win = home_win_map.get(game_id, 0)
        if win == 1:
            gross = stake * (odds_fill - 1.0)
            fee = commission * gross
            pnl = gross - fee
        else:
            pnl = -stake

        bankroll += pnl

        trades.append(
            Trade(
                game_id=game_id,
                sec_left=sec_left,
                side="home",
                odds=odds_fill,
                stake=stake,
                p_model=p_model,
                p_mkt=p_mkt,
                edge=edge,
                ev=ev,
                pnl=pnl,
            )
        )
        last_trade_time_by_game[game_id] = sec_left
        staked_by_game[game_id] = used + stake

        equity_rows.append({"game_id": game_id, "sec_left": sec_left, "bankroll": bankroll})

    trades_df = pd.DataFrame([t.__dict__ for t in trades])
    equity_df = pd.DataFrame(equity_rows)

    summary = {
        "n_trades": int(len(trades_df)),
        "bankroll_start": float(bankroll_start),
        "bankroll_end": float(bankroll),
        "pnl": float(bankroll - bankroll_start),
        "avg_edge": float(trades_df["edge"].mean()) if len(trades_df) else 0.0,
    }

    return {"trades": trades_df, "equity": equity_df, "summary": summary}
