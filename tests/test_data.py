import pandas as pd
import pytest

from aitrading.market.data_fetcher import BitbankClient, BitbankError
from aitrading.market.store import CandleStore
from synthetic import make_candles

DAY = 86_400_000
T0 = 1_704_067_200_000  # 2024-01-01 00:00 UTC


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.urls = []

    def get(self, url, timeout):
        self.urls.append(url)
        status, body = self.responses.pop(0)

        class R:
            status_code = status

            def json(self):
                return body

        return R()


def candle_body(*rows):
    return {"success": 1, "data": {"candlestick": [{"type": "1day", "ohlcv": list(rows)}]}}


def client(responses, now_ms=T0 + 100 * DAY):
    s = FakeSession(responses)
    return BitbankClient(session=s, sleep=lambda _: None, now_ms=lambda: now_ms), s


def test_candles_are_parsed_as_numbers_with_utc_index():
    c, s = client([(200, candle_body(["100", "110", "90", "105", "1.5", T0]))])
    df = c.fetch_candles("btc_jpy", "1day", 2024)
    assert s.urls == ["https://public.bitbank.cc/btc_jpy/candlestick/1day/2024"]
    assert df.index[0] == pd.Timestamp("2024-01-01", tz="UTC")
    assert df.iloc[0].to_dict() == {"open": 100, "high": 110, "low": 90, "close": 105, "volume": 1.5}


def test_unfinished_candle_is_dropped():
    rows = [["1", "1", "1", "1", "1", T0], ["2", "2", "2", "2", "1", T0 + DAY]]
    c, _ = client([(200, candle_body(*rows))], now_ms=T0 + DAY + 1)
    assert len(c.fetch_candles("btc_jpy", "1day", 2024)) == 1


def test_rate_limited_request_is_retried():
    c, s = client([(429, {}), (200, candle_body(["1", "1", "1", "1", "1", T0]))])
    assert len(c.fetch_candles("btc_jpy", "1day", 2024)) == 1
    assert len(s.urls) == 2


def test_api_error_raises_with_code():
    c, _ = client([(200, {"success": 0, "data": {"code": 10000}})])
    with pytest.raises(BitbankError, match="10000"):
        c.fetch_candles("btc_jpy", "1day", 2024)


def test_fee_rates_are_read_per_pair():
    pairs = [{"name": "eth_jpy", "maker_fee_rate_quote": "-0.0002", "taker_fee_rate_quote": "0.0012"}]
    c, _ = client([(200, {"success": 1, "data": {"pairs": pairs}})])
    assert c.fetch_fees() == {"eth_jpy": {"maker": -0.0002, "taker": 0.0012}}


def test_store_round_trips_and_overwrites_same_candle(tmp_path):
    store = CandleStore(tmp_path / "t.db")
    df = make_candles(5)
    store.save_candles("btc_jpy", "1day", df)
    df.iloc[0, df.columns.get_loc("close")] = 1.0
    store.save_candles("btc_jpy", "1day", df)
    pd.testing.assert_frame_equal(store.load_candles("btc_jpy", "1day"), df, check_freq=False)


def test_store_returns_saved_fee(tmp_path):
    store = CandleStore(tmp_path / "t.db")
    assert store.load_taker_fee("eth_jpy") is None
    store.save_fees({"eth_jpy": {"maker": 0.0, "taker": 0.0012}})
    assert store.load_taker_fee("eth_jpy") == 0.0012


def test_quality_check_reports_missing_day_and_broken_candle():
    from aitrading.market.quality import find_problems

    df = make_candles(10)
    assert find_problems(df, "1day") == []
    broken = df.drop(df.index[4]).copy()
    broken.iloc[0, broken.columns.get_loc("high")] = 1.0
    problems = find_problems(broken, "1day")
    assert any("2022-01-05" in p for p in problems)
    assert any("2022-01-01" in p for p in problems)
