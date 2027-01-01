from dataclasses import dataclass


@dataclass
class Verdict:
    result: str  # 合格 / 不合格 / 判定不能
    checks: list  # (項目, 合否, 内容)


def judge(ai, sma, criteria):
    """企画書の判定1。AIを採用する条件を満たすかを調べる。"""
    dd, pf = criteria["max_drawdown"], criteria["min_profit_factor"]
    checks = [
        ("コスト控除後でプラス", ai["total_return"] > 0, f"{ai['total_return']:+.2%}"),
        ("移動平均線の収益率を上回る", ai["total_return"] > sma["total_return"],
         f"{ai['total_return']:+.2%} 対 {sma['total_return']:+.2%}"),
        ("移動平均線のSharpeを上回る", ai["sharpe"] > sma["sharpe"],
         f"{ai['sharpe']:.2f} 対 {sma['sharpe']:.2f}"),
        (f"最大ドローダウン {dd:.0%} 以内", ai["max_drawdown"] <= dd, f"{ai['max_drawdown']:.2%}"),
        (f"Profit Factor {pf} 以上", ai["profit_factor"] >= pf, f"{ai['profit_factor']:.2f}"),
        ("過半数の年でプラス", ai["positive_years"] * 2 > ai["years"],
         f"{ai['positive_years']} / {ai['years']}年"),
    ]
    enough = ai["trades"] >= criteria["min_trades"]
    checks.append((f"取引回数 {criteria['min_trades']}回以上", enough, f"{ai['trades']}回"))
    if not enough:
        result = "判定不能"
    else:
        result = "合格" if all(ok for _, ok, _ in checks) else "不合格"
    return Verdict(result, checks)
