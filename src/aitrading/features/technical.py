"""特徴量。各日の値は、その日の終値までの情報だけで計算する。"""
import numpy as np
import pandas as pd

FEATURES = [
    "ret_1", "ret_3", "ret_5", "ret_10", "ret_20",
    "close_sma20", "close_sma50", "sma20_50", "close_ema12",
    "rsi_14", "macd_hist",
    "atr_pct", "std_20", "std_ratio", "vol_4h", "day_range", "close_position",
    "volume_ratio", "volume_change", "drawdown_60",
    "corr_20", "other_ret_5", "other_ret_20",
]


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, min_periods=n, adjust=False).mean()
    down = (-d).clip(lower=0).ewm(alpha=1 / n, min_periods=n, adjust=False).mean()
    return (100 * up / (up + down)).where(up + down > 0, 50.0).where(up.notna())


def atr(df, n=14):
    prev = df["close"].shift()
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()], axis=1
    ).max(axis=1)
    return tr.rolling(n).mean()


def build_features(daily, other_daily, four_hour):
    """daily: 対象銘柄の日足、other_daily: 比較銘柄の日足、four_hour: 対象銘柄の4時間足。"""
    close = daily["close"]
    ret = np.log(close).diff()
    other = other_daily["close"].reindex(daily.index)
    sma20, sma50 = close.rolling(20).mean(), close.rolling(50).mean()
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    width = (daily["high"] - daily["low"]).replace(0, np.nan)
    volume = daily["volume"].replace(0, np.nan)

    vol_4h = np.log(four_hour["close"]).diff().rolling(42).std()
    vol_4h = vol_4h.groupby(vol_4h.index.floor("D")).last().reindex(daily.index)

    f = pd.DataFrame(index=daily.index)
    for n in (1, 3, 5, 10, 20):
        f[f"ret_{n}"] = close.pct_change(n, fill_method=None)
    f["close_sma20"] = close / sma20 - 1
    f["close_sma50"] = close / sma50 - 1
    f["sma20_50"] = sma20 / sma50 - 1
    f["close_ema12"] = close / close.ewm(span=12, adjust=False).mean() - 1
    f["rsi_14"] = rsi(close)
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / close
    f["atr_pct"] = atr(daily) / close
    f["std_20"] = ret.rolling(20).std()
    f["std_ratio"] = ret.rolling(5).std() / f["std_20"]
    f["vol_4h"] = vol_4h
    f["day_range"] = (daily["high"] - daily["low"]) / close
    f["close_position"] = ((close - daily["low"]) / width).fillna(0.5)
    f["volume_ratio"] = volume / volume.rolling(20).mean()
    f["volume_change"] = np.log(volume).diff()
    f["drawdown_60"] = close / close.rolling(60).max() - 1
    f["corr_20"] = ret.rolling(20).corr(np.log(other).diff())
    f["other_ret_5"] = other.pct_change(5, fill_method=None)
    f["other_ret_20"] = other.pct_change(20, fill_method=None)
    return f[FEATURES]
