from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


@dataclass
class OddsProviderResult:
    odds_snapshots: pd.DataFrame
    meta: Dict[str, Any]


def load_odds_snapshots(cfg: Dict[str, Any], season: int, pbp_events: pd.DataFrame) -> pd.DataFrame:
    provider = (cfg.get("odds", {}) or {}).get("provider", "file")

    if provider == "file":
        path = (cfg.get("odds", {}) or {}).get("file_path")
        if not path:
            raise ValueError("odds.file_path must be set when odds.provider=file")
        if str(path).lower().endswith(".parquet"):
            return pd.read_parquet(path)
        return pd.read_csv(path)

    if provider == "synthetic":
        return _synthetic_odds(cfg=cfg, season=season, pbp_events=pbp_events)
    
    if provider == "betfair":
        from sigqt.market.betfair import load_betfair_odds
        return load_betfair_odds(cfg=cfg, season=season, pbp_events=pbp_events)
    
    if provider == "sportsdataio":
        from sigqt.market.sportsdataio import load_sportsdataio_odds
        return load_sportsdataio_odds(cfg=cfg, season=season, pbp_events=pbp_events)
    
    if provider == "theoddsapi":
        from sigqt.market.theoddsapi import load_theoddsapi_odds
        return load_theoddsapi_odds(cfg=cfg, season=season, pbp_events=pbp_events)

    raise NotImplementedError(
        f"Odds provider '{provider}' not implemented yet. Use 'file' or 'synthetic', "
        f"or implement one of: betfair, sportsdataio, theoddsapi."
    )


def _synthetic_odds(cfg: Dict[str, Any], season: int, pbp_events: pd.DataFrame) -> pd.DataFrame:
    """Pipeline-dev helper.

    Creates odds snapshots from a smooth function of score_diff and time, plus margin + noise.
    """
    synth = (cfg.get("odds", {}) or {}).get("synthetic", {}) or {}
    overround = float(synth.get("overround", 0.03))
    noise_sigma = float(synth.get("noise_sigma", 0.01))

    # Take a subset of pbp events as "snapshot times" (e.g. every Nth event) to mimic irregular updates.
    df = pbp_events.copy()
    if "elapsed" not in df.columns:
        raise ValueError("pbp_events must include elapsed")

    df = df.sort_values(["game_id", "elapsed"], ascending=[True, True])
    # sample ~1 snapshot per 8 events
    mask = (df.groupby("game_id").cumcount() % 8) == 0
    snaps = df.loc[
        mask,
        [
            "game_id",
            "period",
            "clock",
            "elapsed",
            "sec_left",
            "score_home",
            "score_away",
        ],
    ].copy()
    snaps["score_diff"] = snaps["score_home"].astype(float) - snaps["score_away"].astype(float)

    # crude latent probability curve (not a real model)
    z = 0.08 * snaps["score_diff"] + 0.0009 * (snaps["sec_left"] - 24 * 60)
    p = 1.0 / (1.0 + np.exp(-z))

    # Apply overround by inflating implied probs then renormalizing.
    ph = np.clip(p + np.random.normal(0.0, noise_sigma, size=len(snaps)), 1e-4, 1 - 1e-4)
    pa = 1.0 - ph
    ph = ph * (1.0 + overround)
    pa = pa * (1.0 + overround)
    s = ph + pa
    ph_mkt = ph / s
    pa_mkt = pa / s

    snaps["home_odds"] = 1.0 / ph_mkt
    snaps["away_odds"] = 1.0 / pa_mkt
    snaps["source"] = "synthetic"
    return snaps[
        [
            "game_id",
            "period",
            "clock",
            "elapsed",
            "sec_left",
            "home_odds",
            "away_odds",
            "source",
        ]
    ]
