"""SportsDataIO historical odds provider (stub).

To implement:
1. Sign up for SportsDataIO API (https://sportsdata.io/)
2. Use their NBA Odds Historical endpoint
3. Filter for in-play odds (check isPregame flag or timestamp)
4. Map their odds format to our schema

API docs: https://sportsdata.io/developers/api-documentation/nba
Endpoint example: /v3/nba/odds/historical/{date}
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd


def load_sportsdataio_odds(cfg: Dict[str, Any], season: int, pbp_events: pd.DataFrame) -> pd.DataFrame:
    """Load SportsDataIO historical in-play odds for NBA.
    
    Args:
        cfg: Config dict with cfg["odds"]["sportsdataio"]["api_key"]
        season: Season year
        pbp_events: Play-by-play events
    
    Returns:
        DataFrame with columns: game_id, elapsed, sec_left, home_odds, away_odds, source
    """
    raise NotImplementedError(
        "SportsDataIO provider not implemented. Sign up at https://sportsdata.io/ "
        "and implement API client."
    )
    
    # Pseudo-code:
    # api_key = cfg["odds"]["sportsdataio"]["api_key"]
    # base_url = "https://api.sportsdata.io/v3/nba/odds"
    # 
    # game_dates = get_season_dates(season)
    # snapshots = []
    # 
    # for date in game_dates:
    #     resp = requests.get(f"{base_url}/historical/{date}", headers={"Ocp-Apim-Subscription-Key": api_key})
    #     odds_data = resp.json()
    #     
    #     for game in odds_data:
    #         for book_line in game["PregameOdds"] + game["LiveOdds"]:
    #             if book_line["OddsType"] == "Moneyline":
    #                 # Extract home/away odds
    #                 # Map timestamp to game elapsed
    #                 snapshots.append(...)
    # 
    # return pd.DataFrame(snapshots)
