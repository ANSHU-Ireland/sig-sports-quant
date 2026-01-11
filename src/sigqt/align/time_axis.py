from __future__ import annotations

import re
from typing import Tuple


_CLOCK_RE = re.compile(r"^(?P<m>\d{1,2}):(?P<s>\d{2})$")


def parse_clock_mmss(clock: str) -> int:
    """Parse an NBA clock string (MM:SS remaining in period) into seconds remaining."""
    m = _CLOCK_RE.match(clock.strip())
    if not m:
        raise ValueError(f"Invalid clock '{clock}'")
    mm = int(m.group("m"))
    ss = int(m.group("s"))
    return mm * 60 + ss


def period_length_seconds(period: int) -> int:
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")
    return 12 * 60 if period <= 4 else 5 * 60


def period_clock_to_elapsed_seconds(period: int, clock: str) -> int:
    """Monotonic time axis: seconds elapsed since game start.

    This stays monotonic even if the game goes to OT.
    """
    sec_left_in_period = parse_clock_mmss(clock)
    plen = period_length_seconds(period)
    if sec_left_in_period > plen:
        raise ValueError(f"Clock '{clock}' exceeds period length for period={period}")

    if period <= 4:
        elapsed_before = (period - 1) * (12 * 60)
    else:
        # after 4 quarters
        elapsed_before = 4 * (12 * 60) + (period - 5) * (5 * 60)
    return int(elapsed_before + (plen - sec_left_in_period))


def period_clock_to_regulation_sec_left(period: int, clock: str) -> int:
    """Seconds left in regulation (clipped at 0 during OT)."""
    elapsed = period_clock_to_elapsed_seconds(period, clock)
    return int(max(0, 4 * (12 * 60) - elapsed))


def period_clock_to_sec_left(period: int, clock: str, is_ot: bool | None = None) -> int:
    """Backward-compatible alias.

    Historically we used `sec_left` as 'seconds remaining in game'. For OT games this is
    ambiguous without knowing future OT count; we instead use **seconds left in regulation**.
    Use `period_clock_to_elapsed_seconds` for alignment.
    """
    return period_clock_to_regulation_sec_left(period, clock)
