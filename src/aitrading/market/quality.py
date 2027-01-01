import pandas as pd

from .data_fetcher import TIMEFRAME_MS


def find_problems(df, timeframe):
    """欠損した足と、値が矛盾した足を文章で返す。"""
    if df.empty:
        return ["データがありません"]
    step = pd.Timedelta(TIMEFRAME_MS[timeframe], unit="ms")
    expected = pd.date_range(df.index[0], df.index[-1], freq=step)
    problems = [f"欠損: {ts:%Y-%m-%d %H:%M}" for ts in expected.difference(df.index)]
    body = df[["open", "close"]]
    bad = (
        (df["high"] < body.max(axis=1))
        | (df["low"] > body.min(axis=1))
        | (df["low"] <= 0)
        | df.isna().any(axis=1)
    )
    return problems + [f"値の矛盾: {ts:%Y-%m-%d %H:%M}" for ts in df.index[bad]]
