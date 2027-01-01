"""bitbank公開APIからの価格・手数料の取得。APIキーは使わない。"""
import time

import pandas as pd
import requests

PUBLIC_URL = "https://public.bitbank.cc"
API_URL = "https://api.bitbank.cc/v1"
TIMEFRAME_MS = {"1day": 86_400_000, "4hour": 14_400_000}
RETRY_WAIT = [1, 3, 10]


class BitbankError(RuntimeError):
    pass


class BitbankClient:
    def __init__(self, session=None, sleep=time.sleep, now_ms=lambda: int(time.time() * 1000)):
        self.session = session or requests.Session()
        self.sleep = sleep
        self.now_ms = now_ms

    def _get(self, url):
        for wait in [*RETRY_WAIT, None]:
            try:
                res = self.session.get(url, timeout=20)
                if res.status_code == 200:
                    body = res.json()
                    if body.get("success") != 1:
                        raise BitbankError(f"APIエラー code={body.get('data', {}).get('code')}: {url}")
                    return body["data"]
                failure = f"HTTP {res.status_code}"
                if res.status_code != 429 and res.status_code < 500:
                    raise BitbankError(f"{failure}: {url}")
            except (requests.ConnectionError, requests.Timeout) as e:
                failure = type(e).__name__
            if wait is not None:
                self.sleep(wait)
        raise BitbankError(f"接続できませんでした（{failure}）: {url}")

    def fetch_candles(self, pair, timeframe, year):
        """1年分のローソク足。まだ確定していない足は除く。"""
        data = self._get(f"{PUBLIC_URL}/{pair}/candlestick/{timeframe}/{year}")
        rows = data["candlestick"][0]["ohlcv"]
        df = pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume", "ts"])
        df = df[df["ts"] + TIMEFRAME_MS[timeframe] <= self.now_ms()]
        df.index = pd.to_datetime(df.pop("ts"), unit="ms", utc=True).rename("ts")
        return df.astype(float)

    def fetch_fees(self):
        pairs = self._get(f"{API_URL}/spot/pairs")["pairs"]
        return {
            p["name"]: {
                "maker": float(p["maker_fee_rate_quote"]),
                "taker": float(p["taker_fee_rate_quote"]),
            }
            for p in pairs
        }
