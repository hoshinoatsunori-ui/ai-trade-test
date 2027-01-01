import numpy as np
import pandas as pd
import pytest

from aitrading.backtest.metrics import summarize, wilson_interval
from aitrading.backtest.simulator import Costs, simulate
from aitrading.backtest.verdict import judge
from synthetic import bars

FREE = Costs(fee=0.0, slippage=0.0)
FLAT = (100, 100, 100, 100)


def run(rows, entry=(0,), exit_=(), costs=FREE, value=10_000, stop=0.04, tp=0.08, hold=None):
    df = bars(rows)
    n = len(df)
    sig = pd.DataFrame(
        {"entry": np.isin(np.arange(n), entry), "exit": np.isin(np.arange(n), exit_)}, index=df.index
    )
    stops = None if stop is None else pd.Series(stop, index=df.index)
    tps = None if tp is None else pd.Series(tp, index=df.index)
    return simulate(df, sig, pd.Series(float(value), index=df.index), stops, tps, hold, costs)


def test_signal_is_executed_at_next_open_not_same_close():
    t = run([FLAT, (102, 103, 101, 102), FLAT], tp=None).trades.iloc[0]
    assert t.entry_price == 102


def test_stop_is_checked_on_the_entry_day():
    t = run([FLAT, (100, 101, 90, 100), FLAT]).trades.iloc[0]
    assert t.reason == "stop" and t.exit_price == pytest.approx(96)
    assert t.pnl == pytest.approx(-400)


def test_gap_below_stop_fills_at_open():
    t = run([FLAT, FLAT, (80, 85, 79, 82)]).trades.iloc[0]
    assert t.exit_price == 80 and t.pnl == pytest.approx(-2000)


def test_take_profit():
    t = run([FLAT, FLAT, (101, 120, 100, 110)]).trades.iloc[0]
    assert t.reason == "take_profit" and t.pnl == pytest.approx(800)


def test_stop_wins_when_both_levels_are_touched():
    assert run([FLAT, (100, 120, 90, 100)]).trades.iloc[0].reason == "stop"


def test_exit_signal_fills_at_next_open():
    t = run([FLAT, FLAT, (103, 103, 103, 103)], exit_=(1,)).trades.iloc[0]
    assert t.reason == "signal" and t.exit_price == 103


def test_position_is_closed_after_max_holding_days():
    r = run([FLAT] * 10, hold=5)
    t = r.trades.iloc[0]
    assert t.reason == "max_hold" and (t.exit_time - t.entry_time).days == 5


def test_no_second_order_while_holding():
    assert len(run([FLAT] * 6, entry=(0, 1, 2)).trades) == 1


def test_fees_and_slippage_are_charged_on_both_sides():
    r = run([FLAT, FLAT, FLAT], exit_=(1,), costs=Costs(fee=0.001, slippage=0.001))
    # 10,000円で買い100.1、売り99.9、手数料は両側の約定代金の0.1%
    sold = 10_000 * 99.9 / 100.1
    assert r.trades.iloc[0].pnl == pytest.approx(sold - 10_000 - 10 - sold * 0.001)


def test_open_position_is_marked_to_market_and_closed_at_end():
    r = run([FLAT, FLAT, (105, 105, 105, 105)], tp=None)
    assert r.pnl.iloc[1] == pytest.approx(0)
    assert r.pnl.iloc[-1] == pytest.approx(500)
    assert r.trades.iloc[0].reason == "end"


def test_daily_pnl_ends_at_sum_of_trades():
    r = run([FLAT, (100, 101, 90, 100), FLAT, (100, 120, 100, 110)], entry=(0, 2),
            costs=Costs(0.001, 0.0005))
    assert len(r.trades) == 2
    assert r.pnl.iloc[-1] == pytest.approx(r.trades.pnl.sum())


def test_metrics():
    idx = pd.date_range("2024-01-01", periods=4, tz="UTC")
    pnl = pd.Series([0.0, 10_000, -8_000, 4_000], index=idx)
    trades = pd.DataFrame({"pnl": [10_000.0, -18_000, 12_000]})
    m = summarize(pnl, trades, capital=80_000)
    assert m["total_return"] == pytest.approx(0.05)
    assert m["max_drawdown"] == pytest.approx(18_000 / 90_000)
    assert m["profit_factor"] == pytest.approx(22 / 18)
    assert m["trades"] == 3 and m["win_rate"] == pytest.approx(2 / 3)


def test_wilson_interval_for_24_trades_is_about_20_points():
    lo, hi = wilson_interval(12, 24)
    assert (hi - lo) / 2 == pytest.approx(0.186, abs=0.01)


def metrics(**kw):
    base = dict(total_return=0.1, max_drawdown=0.05, profit_factor=1.5, trades=50, win_rate=0.5,
                sharpe=1.0, positive_years=3, years=4)
    return base | kw


CRITERIA = dict(max_drawdown=0.10, min_profit_factor=1.2, min_trades=30)


@pytest.mark.parametrize(
    "ai,sma,expected",
    [
        (metrics(), metrics(total_return=0.05, sharpe=0.5), "合格"),
        (metrics(), metrics(total_return=0.2, sharpe=0.5), "不合格"),
        (metrics(total_return=-0.1), metrics(total_return=-0.2, sharpe=-1), "不合格"),
        (metrics(max_drawdown=0.2), metrics(total_return=0.0, sharpe=0), "不合格"),
        (metrics(profit_factor=1.1), metrics(total_return=0.0, sharpe=0), "不合格"),
        (metrics(positive_years=2), metrics(total_return=0.0, sharpe=0), "不合格"),
        (metrics(trades=10), metrics(total_return=0.0, sharpe=0), "判定不能"),
    ],
)
def test_verdict(ai, sma, expected):
    assert judge(ai, sma, CRITERIA).result == expected
