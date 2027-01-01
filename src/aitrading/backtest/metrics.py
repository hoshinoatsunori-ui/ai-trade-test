import numpy as np


def wilson_interval(wins, n, z=1.96):
    """勝率の95%信頼区間。"""
    if n == 0:
        return (0.0, 1.0)
    p = wins / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (center - half, center + half)


def summarize(pnl, trades, capital):
    equity = capital + pnl
    daily = equity.pct_change().dropna()
    year_end = equity.groupby(equity.index.year).last()
    yearly = year_end.diff().fillna(year_end.iloc[0] - capital)
    wins, losses = trades["pnl"][trades["pnl"] > 0], trades["pnl"][trades["pnl"] <= 0]
    n = len(trades)
    peak = np.maximum(equity.cummax(), capital)
    return {
        "total_return": float(pnl.iloc[-1] / capital),
        "max_drawdown": float(((peak - equity) / peak).max()),
        "sharpe": float(daily.mean() / daily.std() * np.sqrt(365)) if daily.std() > 0 else 0.0,
        "profit_factor": float(wins.sum() / -losses.sum()) if losses.sum() < 0
        else (float("inf") if len(wins) else 0.0),
        "trades": n,
        "win_rate": len(wins) / n if n else 0.0,
        "win_rate_ci": wilson_interval(len(wins), n),
        "yearly_pnl": {int(y): float(v) for y, v in yearly.items()},
        "positive_years": int((yearly > 0).sum()),
        "years": len(yearly),
    }
