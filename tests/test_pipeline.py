import numpy as np
import pandas as pd
import pytest

from aitrading.config import load_config
from aitrading.market.market_ranker import score_market
from aitrading.market.store import CandleStore
from aitrading.pipeline import run_backtest
from synthetic import make_candles, make_predictable_returns


def fill(store, returns=None, n=900):
    for i, pair in enumerate(["btc_jpy", "eth_jpy"]):
        df = make_candles(n, seed=i, returns=None if returns is None else returns(n, i))
        store.save_candles(pair, "1day", df)
        idx = pd.date_range(df.index[0], periods=n * 6, freq="4h", tz="UTC")
        c = np.repeat(df["close"].to_numpy(), 6)
        store.save_candles(pair, "4hour", pd.DataFrame(
            {"open": c, "high": c, "low": c, "close": c, "volume": 1.0}, index=idx))


@pytest.fixture
def store(tmp_path):
    return CandleStore(tmp_path / "t.db")


def test_predictable_market_passes_and_all_strategies_share_a_period(store):
    fill(store, make_predictable_returns)
    res = run_backtest(store, load_config())
    assert set(res.metrics) == {"買って保有", "移動平均線", "RSI", "LightGBM", "XGBoost"}
    assert len({(p.index[0], p.index[-1]) for p in res.pnl.values()}) == 1
    assert res.metrics["LightGBM"]["total_return"] > 0


def test_missing_data_stops_with_instruction(store):
    with pytest.raises(ValueError, match="fetch"):
        run_backtest(store, load_config())


def test_missing_days_stop_the_backtest(store):
    fill(store)
    with store.connect() as c:
        c.execute("DELETE FROM candles WHERE pair='btc_jpy' AND timeframe='1day' AND ts=?",
                  (int(pd.Timestamp("2023-01-10", tz="UTC").timestamp() * 1000),))
    with pytest.raises(ValueError, match="2023-01-10"):
        run_backtest(store, load_config())


def test_market_score_rewards_trend_and_zeroes_unproven_ai():
    cfg = load_config()["market_score"]
    up = make_candles(200, drift=0.02, vol=0.01)
    flat = make_candles(200, drift=0.0, vol=0.01)
    a = score_market(up, round_trip_cost=0.003, auc=0.5, cfg=cfg)
    b = score_market(flat, round_trip_cost=0.003, auc=0.5, cfg=cfg)
    assert a.points["トレンドの明確さ"] > b.points["トレンドの明確さ"]
    assert a.points["AI予測の優位性"] == 0
    assert 0 <= b.total <= 100


def test_illiquid_market_is_excluded_regardless_of_score():
    df = make_candles(200, drift=0.02, vol=0.01)
    df["volume"] = 1e-6
    s = score_market(df, 0.003, auc=0.7, cfg=load_config()["market_score"])
    assert s.decision == "除外"
