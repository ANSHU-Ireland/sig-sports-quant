from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import pandas as pd

from sigqt.market.implied import implied_probs_two_way


def build_timeline(game_id: str, pbp_events: pd.DataFrame, odds_snapshots: pd.DataFrame) -> pd.DataFrame:
    """Build canonical per-snapshot timeline for a single game.

    Alignment rule: for each odds snapshot, join to the latest PBP state strictly BEFORE it.
    We do this on a monotonic key: `elapsed` seconds since game start.
    """
    pbp = pbp_events[pbp_events["game_id"] == game_id].copy()
    odds = odds_snapshots[odds_snapshots["game_id"] == game_id].copy()

    if pbp.empty or odds.empty:
        return pd.DataFrame()

    if "elapsed" not in pbp.columns:
        raise ValueError("pbp_events must include elapsed")
    if "elapsed" not in odds.columns:
        raise ValueError("odds_snapshots must include elapsed")

    pbp = pbp.sort_values("elapsed", ascending=True)
    odds = odds.sort_values("elapsed", ascending=True)

    # Ensure numeric
    pbp["elapsed"] = pd.to_numeric(pbp["elapsed"], errors="coerce")
    odds["elapsed"] = pd.to_numeric(odds["elapsed"], errors="coerce")
    pbp["sec_left"] = pd.to_numeric(pbp.get("sec_left"), errors="coerce")
    odds["sec_left"] = pd.to_numeric(odds.get("sec_left"), errors="coerce")

    pbp = pbp.dropna(subset=["elapsed", "score_home", "score_away"])
    odds = odds.dropna(subset=["elapsed", "home_odds", "away_odds"])

    # Keep only needed columns (drop sec_left from odds to avoid suffix confusion in merge)
    pbp_key = pbp[["elapsed", "sec_left", "score_home", "score_away", "period", "clock", "possession"]].copy()
    odds_key = odds[["elapsed", "home_odds", "away_odds"]].copy()

    # IMPORTANT: merge_asof requires ascending sort by the join key.
    joined = pd.merge_asof(
        odds_key.sort_values("elapsed", ascending=True),
        pbp_key.sort_values("elapsed", ascending=True),
        on="elapsed",
        direction="backward",
        allow_exact_matches=False,
    )

    joined["game_id"] = game_id
    joined["score_diff"] = joined["score_home"].astype(float) - joined["score_away"].astype(float)

    # Drop rows with null scores (e.g., pre-game snapshots with no PBP data yet)
    joined = joined.dropna(subset=["score_home", "score_away"])

    # market implied probs (margin removed)
    ph, pa = [], []
    for ho, ao in zip(joined["home_odds"].astype(float), joined["away_odds"].astype(float)):
        xh, xa = implied_probs_two_way(home_odds=ho, away_odds=ao)
        ph.append(xh)
        pa.append(xa)
    joined["p_mkt_home"] = ph
    joined["p_mkt_away"] = pa

    return joined[
        [
            "game_id",
            "elapsed",
            "sec_left",
            "period",
            "clock",
            "score_home",
            "score_away",
            "score_diff",
            "possession",
            "home_odds",
            "away_odds",
            "p_mkt_home",
            "p_mkt_away",
        ]
    ]


def build_aligned_dataset(pbp_events: pd.DataFrame, odds_snapshots: pd.DataFrame) -> pd.DataFrame:
    game_ids = sorted(set(pbp_events["game_id"]).intersection(set(odds_snapshots["game_id"])))
    parts = []
    for gid in game_ids:
        t = build_timeline(gid, pbp_events=pbp_events, odds_snapshots=odds_snapshots)
        if not t.empty:
            parts.append(t)

    if not parts:
        # empty but with schema
        return pd.DataFrame(
            columns=[
                "game_id",
                "elapsed",
                "sec_left",
                "period",
                "clock",
                "score_home",
                "score_away",
                "score_diff",
                "possession",
                "home_odds",
                "away_odds",
                "p_mkt_home",
                "p_mkt_away",
            ]
        )

    aligned = pd.concat(parts, ignore_index=True)
    _leakage_checks(aligned)
    return aligned


def _leakage_checks(aligned: pd.DataFrame) -> None:
    if (aligned["elapsed"] < 0).any():
        raise ValueError("Found negative elapsed")

    # Ensure market probs are valid.
    if ((aligned["p_mkt_home"] <= 0) | (aligned["p_mkt_home"] >= 1)).any():
        raise ValueError("Invalid market implied probabilities")

    # Ensure no snapshot has null scores.
    if aligned[["score_home", "score_away"]].isna().any().any():
        raise ValueError("Null scores after alignment")
