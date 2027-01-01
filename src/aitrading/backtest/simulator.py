"""1銘柄・現物・買いのみの売買シミュレーター。

約定の前提（迷う場合は不利な方に倒す）:
- シグナルは終値で判定し、翌日の始値で約定する
- 損切りは買った当日から有効。始値が損切り価格を下回ったら始値で約定する
- 同じ日に損切りと利確の両方に届いた場合は、損切りが先とみなす
- 損切り・利確した日の終値シグナルで、翌日に買い直すことがある
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADE_COLUMNS = ["entry_time", "exit_time", "entry_price", "exit_price", "value", "pnl", "reason"]


@dataclass(frozen=True)
class Costs:
    fee: float  # 片道の手数料率
    slippage: float  # 片道の不利幅

    @property
    def round_trip(self):
        return 2 * (self.fee + self.slippage)


@dataclass
class SimResult:
    pnl: pd.Series  # 日ごとの累積損益（円、含み損益込み）
    trades: pd.DataFrame


def simulate(daily, signals, order_values, stops, take_profits, max_hold, costs):
    o, h, l, c = (daily[k].to_numpy() for k in ("open", "high", "low", "close"))
    entry, exit_ = signals["entry"].to_numpy(), signals["exit"].to_numpy()
    values = order_values.to_numpy()
    sl = None if stops is None else stops.to_numpy()
    tp = None if take_profits is None else take_profits.to_numpy()
    times, last = daily.index, len(daily) - 1

    realized, pos, trades = 0.0, None, []
    curve = np.zeros(len(daily))

    def close_position(i, price, reason, slip=True):
        nonlocal realized, pos
        fill = price * (1 - costs.slippage) if slip else price
        proceeds = pos["qty"] * fill
        pnl = proceeds * (1 - costs.fee) - pos["paid"]
        trades.append((times[pos["i"]], times[i], pos["price"], fill, pos["value"], pnl, reason))
        realized += pnl
        pos = None

    for i in range(len(daily)):
        if i > 0:
            if pos and exit_[i - 1]:
                close_position(i, o[i], "signal")
            elif pos and max_hold is not None and i - pos["i"] >= max_hold:
                close_position(i, o[i], "max_hold")
            elif pos is None and entry[i - 1] and not exit_[i - 1] and np.isfinite(values[i - 1]):
                price, value = o[i] * (1 + costs.slippage), values[i - 1]
                pos = dict(
                    i=i, price=price, value=value, qty=value / price, paid=value * (1 + costs.fee),
                    stop=None if sl is None else o[i] * (1 - sl[i - 1]),
                    target=None if tp is None else o[i] * (1 + tp[i - 1]),
                )
            if pos and pos["stop"] is not None and l[i] <= pos["stop"]:
                close_position(i, min(o[i], pos["stop"]), "stop")
            elif pos and pos["target"] is not None and h[i] >= pos["target"]:
                close_position(i, max(o[i], pos["target"]), "take_profit", slip=False)
        if pos and i == last:
            close_position(i, c[i], "end")
        open_pnl = pos["qty"] * c[i] - pos["paid"] if pos else 0.0
        curve[i] = realized + open_pnl

    return SimResult(pd.Series(curve, index=times), pd.DataFrame(trades, columns=TRADE_COLUMNS))
