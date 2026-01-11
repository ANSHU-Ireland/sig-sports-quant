from __future__ import annotations

import time
from typing import List, Optional

import pandas as pd
from tqdm import tqdm

from sigqt.align.time_axis import (
    parse_clock_mmss,
    period_clock_to_elapsed_seconds,
    period_clock_to_regulation_sec_left,
)


def get_game_ids_for_season(season: int, season_type: str = "Regular Season") -> List[str]:
    """Enumerate game IDs for a given season using nba_api.
    
    Args:
        season: Season year (e.g., 2023 for 2023-24 season)
        season_type: "Regular Season", "Playoffs", "Pre Season", "All Star"
    
    Returns:
        List of game_id strings (format: "00XXXXXXXXX")
    """
    try:
        from nba_api.stats.endpoints import leaguegamefinder
    except ImportError:
        raise ImportError("nba_api not installed. Run: pip install nba_api")

    # nba_api uses "YYYY-YY" format for seasons
    season_str = f"{season}-{str(season + 1)[-2:]}"
    
    try:
        finder = leaguegamefinder.LeagueGameFinder(
            season_nullable=season_str,
            season_type_nullable=season_type,
            timeout=30
        )
        games_df = finder.get_data_frames()[0]
        
        if games_df.empty:
            return []
        
        # Extract unique game IDs
        game_ids = games_df["GAME_ID"].unique().tolist()
        return sorted(game_ids)
    except Exception as e:
        raise RuntimeError(f"Failed to fetch game IDs for season {season}: {e}")


def ingest_nba_pbp_season(
    season: int,
    season_type: str = "Regular Season",
    max_games: Optional[int] = None,
    rate_limit_delay: float = 0.6
) -> pd.DataFrame:
    """Download NBA play-by-play for a season via nba_api.

    Args:
        season: Season year (e.g., 2023 for 2023-24 season)
        season_type: "Regular Season", "Playoffs", etc.
        max_games: If set, only pull first N games (for testing)
        rate_limit_delay: Seconds to wait between API calls (avoid rate limiting)

    Returns:
        DataFrame with normalized play-by-play events
    """
    try:
        from nba_api.stats.endpoints import playbyplayv3
    except ImportError:
        raise ImportError("nba_api not installed. Run: pip install nba_api")

    game_ids = get_game_ids_for_season(season=season, season_type=season_type)
    
    if not game_ids:
        print(f"Warning: No games found for season {season}")
        return _empty_pbp_schema()
    
    if max_games is not None:
        game_ids = game_ids[:max_games]
    
    print(f"Fetching play-by-play for {len(game_ids)} games (season {season})")
    
    all_events = []
    for game_id in tqdm(game_ids, desc="Downloading PBP"):
        try:
            pbp = playbyplayv3.PlayByPlayV3(game_id=game_id, timeout=30)
            data = pbp.get_dict()
            
            # Extract actions from response
            actions = []
            if "game" in data and data["game"]:
                actions = data["game"].get("actions", [])
            
            if actions:
                events_df = normalize_pbp_actions(game_id=game_id, actions=actions)
                all_events.append(events_df)
            
            time.sleep(rate_limit_delay)
            
        except Exception as e:
            print(f"\nError fetching game {game_id}: {e}")
            continue
    
    if not all_events:
        print("Warning: No events extracted")
        return _empty_pbp_schema()
    
    combined = pd.concat(all_events, ignore_index=True)
    print(f"Extracted {len(combined):,} events from {len(all_events)} games")
    return combined


def _empty_pbp_schema() -> pd.DataFrame:
    cols = [
        "game_id",
        "event_id",
        "period",
        "clock",
        "elapsed",
        "sec_left",
        "sec_left_period",
        "score_home",
        "score_away",
        "event_type",
        "team",
        "description",
        "possession",
    ]
    return pd.DataFrame(columns=cols)


def normalize_pbp_actions(game_id: str, actions: List[dict]) -> pd.DataFrame:
    """Normalize NBA API play-by-play actions into canonical schema.
    
    Key mappings for PlayByPlayV3 (as of 2024+):
    - period: "period" field
    - clock: "clock" field (format: "PT12M00.00S" or "12:00")
    - score: "scoreHome", "scoreAway"
    - event: "actionType"
    - team: "teamTricode"
    """
    rows = []
    for a in actions:
        period = int(a.get("period") or a.get("periodNumber") or 0)
        clock_raw = a.get("clock") or a.get("clockString") or ""
        
        if not clock_raw or not period:
            continue
        
        # Parse clock (handle both "PT12M00.00S" ISO format and "12:00" simple format)
        clock_s = _parse_nba_clock(clock_raw)
        if not clock_s:
            continue
        
        try:
            sec_left_period = parse_clock_mmss(clock_s)
            elapsed = period_clock_to_elapsed_seconds(period=period, clock=clock_s)
            sec_left = period_clock_to_regulation_sec_left(period=period, clock=clock_s)
        except ValueError:
            # Skip events with invalid clock
            continue

        score_home = a.get("scoreHome")
        score_away = a.get("scoreAway")

        rows.append(
            {
                "game_id": game_id,
                "event_id": a.get("actionNumber") or a.get("actionId") or a.get("eventNum"),
                "period": period,
                "clock": clock_s,
                "elapsed": int(elapsed),
                "sec_left": int(sec_left),
                "sec_left_period": int(sec_left_period),
                "score_home": score_home,
                "score_away": score_away,
                "event_type": a.get("actionType") or a.get("eventType") or "",
                "team": a.get("teamTricode") or a.get("team") or None,
                "description": a.get("description") or a.get("actionDescription") or "",
                "possession": a.get("possession") if "possession" in a else None,
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # Forward-fill scores (events at game start have null scores)
    df = df.sort_values(["period", "elapsed"], ascending=[True, True])
    df["score_home"] = pd.to_numeric(df["score_home"], errors="coerce").ffill().fillna(0)
    df["score_away"] = pd.to_numeric(df["score_away"], errors="coerce").ffill().fillna(0)
    
    return df


def _parse_nba_clock(clock_raw: str) -> Optional[str]:
    """Convert NBA API clock formats to MM:SS.
    
    Examples:
    - "PT12M00.00S" → "12:00"
    - "PT05M23.00S" → "05:23"
    - "12:00" → "12:00"
    """
    clock_raw = clock_raw.strip()
    
    # Already in MM:SS format
    if ":" in clock_raw and not clock_raw.startswith("PT"):
        parts = clock_raw.split(":")
        if len(parts) == 2:
            try:
                mm = int(float(parts[0]))
                ss = int(float(parts[1]))
                return f"{mm:02d}:{ss:02d}"
            except ValueError:
                pass
    
    # ISO 8601 duration format: PT12M00.00S
    if clock_raw.startswith("PT") and "M" in clock_raw:
        try:
            clock_raw = clock_raw[2:]  # strip "PT"
            if "M" in clock_raw and "S" in clock_raw:
                m_part, s_part = clock_raw.split("M")
                s_part = s_part.rstrip("S")
                mm = int(float(m_part))
                ss = int(float(s_part))
                return f"{mm:02d}:{ss:02d}"
        except (ValueError, IndexError):
            pass
    
    return None
