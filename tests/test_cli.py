import pandas as pd

from aitrading.backtest.report import render, save
from aitrading.cli import fetch
from aitrading.config import load_config
from aitrading.market.store import CandleStore
from aitrading.pipeline import run_backtest
from synthetic import make_candles
from test_pipeline import fill


class FakeClient:
    def __init__(self):
        self.calls = []

    def fetch_candles(self, pair, timeframe, year):
        self.calls.append((pair, timeframe, year))
        return make_candles(3, start=f"{year}-01-01")

    def fetch_fees(self):
        return {"btc_jpy": {"maker": 0.0, "taker": 0.001}, "xrp_jpy": {"maker": 0.0, "taker": 0.9}}


def test_fetch_gets_all_years_first_then_only_recent(tmp_path):
    store, cfg = CandleStore(tmp_path / "t.db"), load_config()
    cfg["data"]["start_year"] = 2024
    first, second = FakeClient(), FakeClient()
    fetch(store, cfg, first, this_year=2026)
    fetch(store, cfg, second, this_year=2026)
    assert {c[2] for c in first.calls} == {2024, 2025, 2026}
    assert {c[2] for c in second.calls} == {2026}
    assert len(store.load_candles("btc_jpy", "1day")) == 9
    assert store.load_taker_fee("btc_jpy") == 0.001


def test_report_states_verdict_period_and_every_strategy(tmp_path):
    store, cfg = CandleStore(tmp_path / "t.db"), load_config()
    fill(store)
    res = run_backtest(store, cfg)
    text = render(res, cfg)
    assert f"判定1：{res.verdict.result}" in text
    for name in res.metrics:
        assert name in text
    start = next(iter(res.pnl.values())).index[0]
    assert f"{start:%Y-%m-%d}" in text
    save(res, cfg, tmp_path / "out")
    assert (tmp_path / "out" / "backtest.md").read_text(encoding="utf-8") == text
    trades = pd.read_csv(tmp_path / "out" / "trades.csv")
    assert set(trades["strategy"]) <= set(res.metrics)
