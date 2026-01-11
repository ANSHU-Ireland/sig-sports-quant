import numpy as np

from sigqt.market.implied import implied_probs_two_way


def test_implied_probs_sum_to_one():
    ph, pa = implied_probs_two_way(home_odds=2.0, away_odds=2.0)
    assert abs((ph + pa) - 1.0) < 1e-12


def test_implied_probs_handles_overround():
    ph, pa = implied_probs_two_way(home_odds=1.9, away_odds=2.1)
    assert 0 < ph < 1
    assert 0 < pa < 1
    assert abs((ph + pa) - 1.0) < 1e-12
