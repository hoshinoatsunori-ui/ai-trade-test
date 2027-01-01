import numpy as np
import pandas as pd
import pytest

from aitrading.features.technical import build_features
from aitrading.models.walkforward import future_return, splits, walk_forward
from synthetic import make_candles, make_predictable_returns

PARAMS = dict(horizons=(5, 10, 15), min_train_days=365, test_days=90)


def panel(df):
    other = make_candles(len(df), seed=99)
    h4 = pd.DataFrame(
        {"close": np.repeat(df["close"].to_numpy(), 6)},
        index=pd.date_range(df.index[0], periods=len(df) * 6, freq="4h", tz="UTC"),
    )
    return {"btc_jpy": (df, build_features(df, other, h4))}


def test_future_return_is_unknown_at_the_end():
    r = future_return(pd.Series([100.0, 110.0, 121.0]), 1)
    assert r.iloc[0] == pytest.approx(0.1)
    assert np.isnan(r.iloc[-1])


def test_training_labels_end_before_test_period_starts():
    for train, test in splits(900, min_train=365, test_days=90, gap=15):
        assert train[-1] + 15 < test[0]
        assert len(train) >= 365


def test_test_periods_cover_latest_day_without_overlap():
    tests = np.concatenate([t for _, t in splits(900, 365, 90, 15)])
    assert tests[-1] == 899
    assert len(tests) == len(set(tests))


def test_too_little_history_is_rejected():
    with pytest.raises(ValueError, match="不足"):
        splits(300, 365, 90, 15)


@pytest.mark.parametrize("name", ["lightgbm", "xgboost"])
def test_model_finds_planted_pattern(name):
    df = make_candles(900, returns=make_predictable_returns(900))
    res = walk_forward(panel(df), model=name, **PARAMS)
    assert res.auc[5] > 0.7


def test_model_finds_nothing_in_random_walk():
    aucs = [
        walk_forward(panel(make_candles(900, seed=s)), model="lightgbm", **PARAMS).auc[5]
        for s in range(3)
    ]
    assert np.mean(aucs) < 0.6


def test_predictions_do_not_change_when_later_prices_change():
    df = make_candles(900, seed=5)
    changed = df.copy()
    changed.iloc[700:, :4] *= np.linspace(1, 3, 200)[:, None]
    a = walk_forward(panel(df), model="lightgbm", **PARAMS).predictions["btc_jpy"]
    b = walk_forward(panel(changed), model="lightgbm", **PARAMS).predictions["btc_jpy"]
    day = df.index[699]
    assert len(a.loc[:day]) > 100
    pd.testing.assert_frame_equal(a.loc[:day], b.loc[:day])
