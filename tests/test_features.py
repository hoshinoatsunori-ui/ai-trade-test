import numpy as np
import pandas as pd

from aitrading.features.technical import FEATURES, atr, build_features, rsi
from synthetic import bars, make_candles


def four_hour(daily):
    idx = pd.date_range(daily.index[0], periods=len(daily) * 6, freq="4h", tz="UTC")
    close = np.repeat(daily["close"].to_numpy(), 6) * (1 + 0.001 * np.sin(np.arange(len(idx))))
    return pd.DataFrame({"close": close}, index=idx)


def test_rsi_is_100_when_price_only_rises_and_0_when_only_falls():
    up = pd.Series(np.arange(1.0, 40))
    assert rsi(up, 14).iloc[-1] == 100
    assert rsi(up[::-1].reset_index(drop=True), 14).iloc[-1] == 0


def test_atr_uses_gap_from_previous_close():
    df = bars([(10, 10, 10, 10), (20, 21, 20, 20)])
    assert atr(df, 1).iloc[-1] == 11  # 21 - 前日終値10


def test_features_do_not_use_future_prices():
    a, b = make_candles(200, seed=1), make_candles(200, seed=2)
    full = build_features(a, b, four_hour(a))
    cut = build_features(a.iloc[:150], b.iloc[:150], four_hour(a).iloc[: 150 * 6])
    pd.testing.assert_frame_equal(full.iloc[:150], cut, check_freq=False)


def test_features_are_independent_of_price_level():
    a, b = make_candles(200, seed=1), make_candles(200, seed=2)
    scaled = a.copy()
    scaled[["open", "high", "low", "close"]] *= 10
    pd.testing.assert_frame_equal(
        build_features(a, b, four_hour(a)), build_features(scaled, b, four_hour(scaled))
    )


def test_all_declared_features_are_available_after_warmup():
    a, b = make_candles(200, seed=1), make_candles(200, seed=2)
    f = build_features(a, b, four_hour(a))
    assert list(f.columns) == FEATURES
    assert 20 <= len(FEATURES) <= 30
    assert f.iloc[60:].notna().all().all()
