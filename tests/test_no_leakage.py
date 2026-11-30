import numpy as np
import pandas as pd
import pytest

from src import data, evaluation
from src.features import FEATURES, make_features


@pytest.fixture(scope="module")
def raw():
    return data.load()


def test_features_do_not_look_ahead(raw):
    """Если испортить будущее (после дня t), признаки до дня t не должны измениться."""
    cut = raw.index[len(raw) // 2]
    spoiled = raw.copy()
    future = spoiled.index > cut
    spoiled.loc[future, ["Open", "High", "Low", "Close", "Adj Close"]] *= 3.0
    spoiled.loc[future, "Volume"] *= 5

    a = make_features(raw).loc[:cut, FEATURES]
    b = make_features(spoiled).loc[:cut, FEATURES]
    pd.testing.assert_frame_equal(a, b)


def test_target_is_next_day_return(raw):
    f = make_features(raw)
    expected = np.log(f["next_close"] / f["close"])
    np.testing.assert_allclose(f["target"], expected, rtol=1e-9)


def test_no_nans_in_features(raw):
    assert make_features(raw)[FEATURES + ["target"]].notna().all().all()


def test_naive_baseline_has_zero_r2():
    y = np.array([0.01, -0.02, 0.005])
    m = evaluation.metrics(y, np.zeros(3), np.ones(3), np.exp(y))
    assert m["r2_oos_vs_naive"] == pytest.approx(0.0)


def test_backtest_long_always_equals_buy_and_hold():
    y = np.array([0.01, -0.02, 0.03])
    bt = evaluation.backtest(y, np.ones(3))
    np.testing.assert_allclose(bt["strategy"], bt["buy_and_hold"])
