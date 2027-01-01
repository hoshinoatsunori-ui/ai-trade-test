"""データの読み込みから戦略の比較までをつなぐ。"""
from dataclasses import dataclass

import pandas as pd

from .backtest.metrics import summarize
from .backtest.simulator import Costs, simulate
from .backtest.verdict import Verdict, judge
from .features.technical import build_features
from .market.market_ranker import score_market
from .market.quality import find_problems
from .models.walkforward import walk_forward
from .strategy.position_sizing import order_value
from .strategy.signals import ai_signals, buy_and_hold, rsi_signals, sma_signals

MODELS = {"LightGBM": "lightgbm", "XGBoost": "xgboost"}


@dataclass
class BacktestResult:
    metrics: dict  # 戦略名 -> 指標
    pnl: dict  # 戦略名 -> 累積損益（全銘柄合計）
    trades: dict  # 戦略名 -> 取引一覧
    models: dict  # モデル名 -> WalkForwardResult
    scores: dict  # 銘柄 -> MarketScore
    costs: dict  # 銘柄 -> Costs
    verdict: Verdict


def load_panel(store, cfg):
    candles = {}
    for pair in cfg["pairs"]:
        for tf in cfg["data"]["timeframes"]:
            df = store.load_candles(pair, tf)
            problems = find_problems(df, tf)
            if problems:
                shown = "\n  ".join(problems[:10])
                raise ValueError(
                    f"{pair} {tf} のデータに問題が{len(problems)}件あります。"
                    f"先に python main.py fetch を実行してください。\n  {shown}"
                )
            candles[pair, tf] = df
    a, b = cfg["pairs"]
    return {
        p: (candles[p, "1day"],
            build_features(candles[p, "1day"], candles[q, "1day"], candles[p, "4hour"]))
        for p, q in ((a, b), (b, a))
    }


def pair_costs(store, cfg):
    out = {}
    for p in cfg["pairs"]:
        fee = store.load_taker_fee(p)
        fee = cfg["costs"]["fallback_taker_fee"][p] if fee is None else fee
        out[p] = Costs(fee, cfg["costs"]["slippage"])
    return out


def run_backtest(store, cfg):
    panel, costs = load_panel(store, cfg), pair_costs(store, cfg)
    risk, ai = cfg["risk"], cfg["ai_strategy"]
    cap = risk["max_invested"] / len(panel)
    models = {label: walk_forward(panel, model=name, **cfg["model"]) for label, name in MODELS.items()}
    period = next(iter(models["LightGBM"].predictions.values())).index

    pnl, trades = {}, {}

    def run(label, signals, sized=True, take_profit=False, max_hold=None):
        curves, rows = [], []
        for p, (daily, feats) in panel.items():
            d = daily.loc[period]
            stop = (feats["atr_pct"] * risk["atr_multiple"]).clip(risk["min_stop"], risk["max_stop"])
            stop = stop.loc[period]
            value = stop.map(lambda s: order_value(risk["loss_per_trade"], s, costs[p].round_trip, cap))
            if not sized:
                value = pd.Series(cap, index=period)
            r = simulate(
                d, signals(p, daily, feats).loc[period], value, stop if sized else None,
                stop * risk["reward_ratio"] if take_profit else None, max_hold, costs[p],
            )
            curves.append(r.pnl)
            rows.append(r.trades.assign(pair=p))
        pnl[label] = sum(curves)
        trades[label] = pd.concat([t for t in rows if len(t)] or rows[:1], ignore_index=True)

    run("買って保有", lambda p, d, f: buy_and_hold(d), sized=False)
    run("移動平均線", lambda p, d, f: sma_signals(d, start=period[0]))
    run("RSI", lambda p, d, f: rsi_signals(d))
    for label, res in models.items():
        run(
            label,
            lambda p, d, f, res=res: ai_signals(
                res.predictions[p], f, costs[p].round_trip, ai["min_edge"], ai["max_rsi"]),
            take_profit=True, max_hold=ai["max_hold_days"],
        )

    metrics = {k: summarize(pnl[k], trades[k], risk["capital"]) for k in pnl}
    scores = {
        p: score_market(d, costs[p].round_trip, models["LightGBM"].pair_auc[p], cfg["market_score"])
        for p, (d, _) in panel.items()
    }
    verdict = judge(metrics["LightGBM"], metrics["移動平均線"], cfg["criteria"])
    return BacktestResult(metrics, pnl, trades, models, scores, costs, verdict)
