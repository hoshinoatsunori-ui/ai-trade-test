"""売買シグナル。終値の時点で判定し、約定は翌日の始値（simulator側）。"""
import pandas as pd

from ..features.technical import rsi


def _signals(entry, exit_):
    return pd.DataFrame({"entry": entry.astype(bool), "exit": exit_.astype(bool)})


def buy_and_hold(daily):
    always = pd.Series(True, index=daily.index)
    return _signals(always, ~always)


def sma_signals(daily, fast=20, slow=50, start=None):
    """ゴールデンクロスで買い、デッドクロスで売る。start時点で上昇中なら、その日に買う。"""
    a, b = daily["close"].rolling(fast).mean(), daily["close"].rolling(slow).mean()
    above, known = a > b, b.notna() & b.shift().notna()
    before = above.shift(fill_value=False)
    entry = known & above & ~before
    if start is not None:
        entry |= known & above & (daily.index == start)
    return _signals(entry, known & ~above & before)


def rsi_signals(daily, low=30, high=70):
    r = rsi(daily["close"])
    return _signals((r >= low) & (r.shift() < low), r >= high)


def ai_signals(pred, feats, round_trip_cost, min_edge, max_rsi):
    exp = pred["expected_return"]
    f = feats.reindex(pred.index)
    entry = (exp - round_trip_cost >= min_edge) & (f["rsi_14"] < max_rsi) & (f["sma20_50"] > 0)
    return _signals(entry, exp < 0)
