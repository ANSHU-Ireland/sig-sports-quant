"""The Odds API historical odds provider (stub).

To implement:
1. Sign up for The Odds API (https://the-odds-api.com/)
2. Purchase historical data package
3. Use their historical endpoint for NBA h2h (moneyline)
4. Snapshots are typically every 5-10 minutes during games

API docs: https://the-odds-api.com/liveapi/guides/v4/#historical-odds
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd


def load_theoddsapi_odds(cfg: Dict[str, Any], season: int, pbp_events: pd.DataFrame) -> pd.DataFrame:
    """Load The Odds API historical odds for NBA moneyline.
    
    Args:
        cfg: Config dict with cfg["odds"]["theoddsapi"]["api_key"]
        season: Season year
        pbp_events: Play-by-play events
    
    Returns:
        DataFrame with columns: game_id, elapsed, sec_left, home_odds, away_odds, source
    """
    raise NotImplementedError(
        "The Odds API provider not implemented. Purchase historical data from "
        "https://the-odds-api.com/historical-odds-data/"
    )
    
    # Pseudo-code:
    # api_key = cfg["odds"]["theoddsapi"]["api_key"]
    # base_url = "https://api.the-odds-api.com/v4/historical"
    # 
    # game_ids = pbp_events["game_id"].unique()
    # snapshots = []
    # 
    # for game_id in game_ids:
    #     # Map game_id to The Odds API event_id (requires lookup table)
    #     event_id = map_nba_game_to_odds_api(game_id)
    #     
    #     resp = requests.get(
    #         f"{base_url}/sports/basketball_nba/events/{event_id}/odds",
    #         params={"apiKey": api_key, "markets": "h2h", "oddsFormat": "decimal"}
    #     )
    #     odds_history = resp.json()
    #     
    #     for snapshot in odds_history:
    #         timestamp = snapshot["timestamp"]
    #         # Map timestamp to elapsed seconds
    #         # Extract home/away odds from bookmakers (use average or best line)
    #         snapshots.append(...)
    # 
    # return pd.DataFrame(snapshots)
