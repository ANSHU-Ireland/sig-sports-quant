from __future__ import annotations

import pandas as pd


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    out["score_diff"] = df["score_diff"].astype(float)
    out["sec_left"] = df["sec_left"].astype(float)
    out["score_diff_x_sec_left"] = out["score_diff"] * out["sec_left"]

    # possession one-hot (if unknown, all zeros)
    poss = df.get("possession")
    if poss is None:
        out["possession_home"] = 0.0
        out["possession_away"] = 0.0
    else:
        poss_str = poss.astype(str).str.lower()
        out["possession_home"] = (poss_str == "home").astype(float)
        out["possession_away"] = (poss_str == "away").astype(float)

    out["is_ot"] = (df["period"].astype(int) >= 5).astype(float)

    # optional pregame prior (if missing, 0.5)
    if "pregame_prob" in df.columns:
        out["pregame_prob"] = df["pregame_prob"].astype(float).fillna(0.5)
    else:
        out["pregame_prob"] = 0.5

    return out
