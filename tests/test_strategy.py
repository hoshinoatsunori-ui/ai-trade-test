import numpy as np
import pandas as pd
import pytest

from aitrading.strategy.position_sizing import order_value
from aitrading.strategy.signals import ai_signals, buy_and_hold, rsi_signals, sma_signals
from synthetic import bars, make_candles


def test_order_value_matches_plan_example():
    # 企画書: 400円 ÷ (4% + 0.2%) = 約9,500円
    assert order_value(400, 0.04, 0.002, cap=20_000) == pytest.approx(9523.8, abs=0.1)


def test_order_value_is_capped():
    assert order_value(400, 0.01, 0.002, cap=20_000) == 20_000


def test_sma_enters_once_per_golden_cross():
    close = np.r_[np.linspace(200, 100, 80), np.linspace(100, 200, 80)]
    df = bars([(c, c, c, c) for c in close])
    s = sma_signals(df)
    assert s["entry"].sum() == 1
    assert s["entry"].idxmax() > df.index[80]


def test_rsi_buys_recovery_from_oversold_and_exits_overbought():
    close = np.r_[np.linspace(200, 100, 40), np.linspace(100, 200, 40)]
    s = rsi_signals(bars([(c, c, c, c) for c in close]))
    assert s["entry"].sum() == 1
    assert s.index[s["exit"]][0] > s["entry"].idxmax()


def test_buy_and_hold_never_exits():
    s = buy_and_hold(make_candles(10))
    assert s["entry"].iloc[0] and not s["exit"].any()


def ai_inputs(expected, rsi=50.0, trend=0.02):
    idx = pd.date_range("2024-01-01", periods=1, tz="UTC")
    pred = pd.DataFrame({"expected_return": [expected]}, index=idx)
    feats = pd.DataFrame({"rsi_14": [rsi], "sma20_50": [trend]}, index=idx)
    return pred, feats


@pytest.mark.parametrize(
    "expected,rsi,trend,entry",
    [
        (0.02, 50, 0.02, True),
        (0.004, 50, 0.02, False),  # 期待収益がコスト+余裕に届かない
        (0.02, 80, 0.02, False),  # 過熱
        (0.02, 50, -0.02, False),  # 上昇トレンドでない
        (np.nan, 50, 0.02, False),  # 予測なし
    ],
)
def test_ai_entry_requires_edge_trend_and_no_overheating(expected, rsi, trend, entry):
    pred, feats = ai_inputs(expected, rsi, trend)
    s = ai_signals(pred, feats, round_trip_cost=0.003, min_edge=0.005, max_rsi=70)
    assert bool(s["entry"].iloc[0]) is entry


def test_ai_exits_when_expected_return_turns_negative():
    pred, feats = ai_inputs(-0.001)
    assert ai_signals(pred, feats, 0.003, 0.005, 70)["exit"].iloc[0]


def test_sma_joins_uptrend_already_running_at_evaluation_start():
    close = np.r_[np.linspace(200, 100, 80), np.linspace(100, 200, 80)]
    df = bars([(c, c, c, c) for c in close])
    start = df.index[150]
    assert sma_signals(df, start=start)["entry"].loc[start]
    falling = df.index[70]
    assert not sma_signals(df, start=falling)["entry"].loc[falling]
