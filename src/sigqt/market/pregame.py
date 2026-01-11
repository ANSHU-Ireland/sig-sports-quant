from __future__ import annotations

import pandas as pd

from sigqt.market.implied import implied_probs_two_way


def add_pregame_priors(aligned: pd.DataFrame, pregame_odds: pd.DataFrame) -> pd.DataFrame:
    """Enrich aligned dataset with pre-game implied probabilities.
    
    Args:
        aligned: Aligned in-play dataset (output of build_aligned_dataset)
        pregame_odds: DataFrame with columns [game_id, home_odds_open, away_odds_open]
    
    Returns:
        aligned with added column: pregame_prob (home win probability from opening line)
    """
    if pregame_odds.empty:
        aligned["pregame_prob"] = 0.5
        return aligned
    
    # Compute pregame implied probs
    priors = []
    for _, row in pregame_odds.iterrows():
        try:
            ph, _ = implied_probs_two_way(
                home_odds=float(row["home_odds_open"]),
                away_odds=float(row["away_odds_open"])
            )
            priors.append({"game_id": row["game_id"], "pregame_prob": ph})
        except (ValueError, KeyError):
            continue
    
    if not priors:
        aligned["pregame_prob"] = 0.5
        return aligned
    
    prior_df = pd.DataFrame(priors)
    aligned = aligned.merge(prior_df, on="game_id", how="left")
    aligned["pregame_prob"] = aligned["pregame_prob"].fillna(0.5)
    return aligned


def synthetic_pregame_odds(pbp_events: pd.DataFrame) -> pd.DataFrame:
    """Generate synthetic pre-game odds for dev/testing.
    
    Uses a simple model: home team has 52-58% implied win prob (varies by game).
    """
    games = pbp_events["game_id"].unique()
    import numpy as np
    
    rows = []
    for gid in games:
        # Random home advantage between 52-58%
        p_home = 0.52 + 0.06 * np.random.rand()
        p_away = 1.0 - p_home
        
        # Add overround
        s = p_home + p_away
        p_home = p_home * 1.03 / s
        p_away = p_away * 1.03 / s
        
        rows.append({
            "game_id": gid,
            "home_odds_open": 1.0 / p_home,
            "away_odds_open": 1.0 / p_away,
        })
    
    return pd.DataFrame(rows)
