"""テスト用の人工価格データ。実際の相場ではない。"""
import numpy as np
import pandas as pd


def make_candles(n=900, seed=0, start="2022-01-01", drift=0.0, vol=0.03, returns=None):
    rng = np.random.default_rng(seed)
    r = rng.normal(drift, vol, n) if returns is None else np.asarray(returns)
    close = 5_000_000 * np.exp(np.cumsum(r))
    open_ = np.concatenate([[5_000_000], close[:-1]])
    spread = np.abs(rng.normal(0, vol / 2, (2, n)))
    return pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) * (1 + spread[0]),
            "low": np.minimum(open_, close) * (1 - spread[1]),
            "close": close,
            "volume": rng.uniform(100, 300, n),
        },
        index=pd.date_range(start, periods=n, freq="D", tz="UTC", name="ts"),
    )


def make_predictable_returns(n, seed=0):
    """20日ごとに上昇局面と下落局面が交代する系列（過去から予測できる）。"""
    rng = np.random.default_rng(seed)
    regime = np.where((np.arange(n) // 20) % 2 == 0, 0.015, -0.015)
    return regime + rng.normal(0, 0.005, n)


def bars(rows):
    """[(open, high, low, close), ...] から日足を作る。"""
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], dtype=float)
    df["volume"] = 1.0
    df.index = pd.date_range("2024-01-01", periods=len(df), freq="D", tz="UTC", name="ts")
    return df
