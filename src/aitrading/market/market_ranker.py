"""市場評価スコア（100点満点）。"""
from dataclasses import dataclass

import numpy as np


@dataclass
class MarketScore:
    points: dict
    total: float
    decision: str


def _ramp(x, zero, full):
    return float(np.clip((x - zero) / (full - zero), 0, 1))


def score_market(daily, round_trip_cost, auc, cfg):
    close = daily["close"]
    window = close.iloc[-61:]
    path = window.diff().abs().sum()
    efficiency = abs(window.iloc[-1] - window.iloc[0]) / path if path else 0.0
    vol = float(np.log(close).diff().iloc[-30:].std() * np.sqrt(365))
    turnover = float((close * daily["volume"]).iloc[-30:].mean())

    v, liq = cfg["volatility"], cfg["liquidity"]
    vol_score = min(_ramp(vol, v["low"], v["best_low"]), _ramp(vol, v["high"], v["best_high"]))
    liquidity = _ramp(np.log10(max(turnover, 1.0)), np.log10(liq["zero"]), np.log10(liq["full"]))
    parts = {
        "トレンドの明確さ": ("trend", _ramp(efficiency, cfg["trend"]["zero"], cfg["trend"]["full"])),
        "ボラティリティ": ("volatility", vol_score),
        "流動性": ("liquidity", liquidity),
        "取引コスト": ("cost", _ramp(round_trip_cost, cfg["cost"]["zero"], cfg["cost"]["full"])),
        "AI予測の優位性": ("ai_edge", _ramp(auc, cfg["ai_edge"]["zero"], cfg["ai_edge"]["full"])),
    }
    points = {label: cfg[key]["points"] * ratio for label, (key, ratio) in parts.items()}
    total = sum(points.values())
    if liquidity == 0 or not np.isfinite(total):
        decision = "除外"
    elif total >= cfg["candidate"]:
        decision = "売買候補"
    elif total >= cfg["watch"]:
        decision = "監視対象"
    else:
        decision = "取引しない"
    return MarketScore(points, total, decision)
