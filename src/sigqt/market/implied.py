from __future__ import annotations

from typing import Tuple


def implied_probs_two_way(home_odds: float, away_odds: float) -> Tuple[float, float]:
    """Convert two-way decimal odds to implied probs with overround removal."""
    if home_odds <= 1.0 or away_odds <= 1.0:
        raise ValueError("Decimal odds must be > 1.0")
    ph_raw = 1.0 / home_odds
    pa_raw = 1.0 / away_odds
    s = ph_raw + pa_raw
    return ph_raw / s, pa_raw / s
