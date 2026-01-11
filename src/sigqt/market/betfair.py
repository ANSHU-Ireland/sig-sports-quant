"""Betfair Exchange historical odds provider (stub).

To implement:
1. Obtain Betfair historical stream data for NBA (purchase from historicdata.betfair.com)
2. Parse the JSON stream format (market snapshots with back/lay prices)
3. Extract moneyline market data
4. Map Betfair timestamps to game elapsed time
5. Return standardized schema

Expected schema:
- game_id: NBA game identifier (match to pbp_events)
- elapsed: seconds since game start (monotonic)
- sec_left: seconds left in regulation (for features)
- home_odds: decimal odds for home team (use best back price or mid)
- away_odds: decimal odds for away team
- source: "betfair"
- Optional: back_size, lay_size (liquidity indicators)
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd


def load_betfair_odds(cfg: Dict[str, Any], season: int, pbp_events: pd.DataFrame) -> pd.DataFrame:
    """Load Betfair Exchange historical odds for NBA moneyline markets.
    
    Args:
        cfg: Config dict with cfg["odds"]["betfair"]["data_path"]
        season: Season year (e.g., 2023)
        pbp_events: Play-by-play events (used to determine game coverage)
    
    Returns:
        DataFrame with columns: game_id, elapsed, sec_left, home_odds, away_odds, source
    """
    raise NotImplementedError(
        "Betfair provider not implemented. Purchase historical data from "
        "https://historicdata.betfair.com/ and implement parsing logic."
    )
    
    # Pseudo-code outline:
    # data_path = Path(cfg["odds"]["betfair"]["data_path"])
    # files = list(data_path.glob(f"nba_{season}_*.json"))
    # 
    # snapshots = []
    # for f in files:
    #     # Parse Betfair stream JSON
    #     # Extract market snapshots where marketType == "MATCH_ODDS"
    #     # Map runner IDs to home/away
    #     # Convert best back price to decimal odds
    #     # Align timestamp to game elapsed time
    #     snapshots.append(...)
    # 
    # return pd.DataFrame(snapshots)
