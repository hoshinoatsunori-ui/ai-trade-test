from pathlib import Path

import pandas as pd


def _table(header, rows):
    lines = ["| " + " | ".join(map(str, header)) + " |", "|" + " --- |" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def render(res, cfg):
    days = next(iter(res.pnl.values())).index
    m = res.metrics
    years = sorted(m["LightGBM"]["yearly_pnl"])
    horizons = cfg["model"]["horizons"]
    parts = [
        "# バックテスト結果",
        f"## 判定1：{res.verdict.result}",
        "LightGBMを採用する条件を満たしたかの判定です。",
        _table(["条件", "結果", "内容"],
               [(n, "○" if ok else "×", d) for n, ok, d in res.verdict.checks]),
        "## 戦略の比較",
        f"期間は{days[0]:%Y-%m-%d}〜{days[-1]:%Y-%m-%d}（{len(days)}日）で、"
        f"全戦略に共通です。元本{cfg['risk']['capital']:,}円に対する損益で、コストを含みます。",
        _table(
            ["戦略", "収益率", "最大DD", "Sharpe", "PF", "取引", "勝率（95%区間）"],
            [(k, f"{v['total_return']:+.2%}", f"{v['max_drawdown']:.2%}", f"{v['sharpe']:.2f}",
              f"{v['profit_factor']:.2f}", v["trades"],
              f"{v['win_rate']:.0%}（{v['win_rate_ci'][0]:.0%}〜{v['win_rate_ci'][1]:.0%}）")
             for k, v in m.items()],
        ),
        "### 年ごとの損益（円）",
        _table(["戦略", *years],
               [(k, *(f"{v['yearly_pnl'][y]:+,.0f}" for y in years)) for k, v in m.items()]),
        "## 予測力（未学習期間のAUC）",
        "0.5は当てずっぽうと同じです。",
        _table(["モデル", *(f"{h}日後" for h in horizons)],
               [(k, *(f"{r.auc[h]:.3f}" for h in horizons)) for k, r in res.models.items()]),
        "LightGBMが重視した特徴量（上位5つ）："
        + "、".join(res.models["LightGBM"].importance.index[:5]),
        "## 市場評価スコア（最新日）",
        "配点と基準は仮の値です。このスコアは、上のバックテストの売買には使っていません。",
        _table(["銘柄", *next(iter(res.scores.values())).points, "合計", "判定"],
               [(p, *(f"{x:.1f}" for x in s.points.values()), f"{s.total:.1f}", s.decision)
                for p, s in res.scores.items()]),
        "## 計算の前提",
        "\n".join(
            [f"- {p}：手数料は片道{c.fee:.2%}、不利幅は片道{c.slippage:.2%}"
             for p, c in res.costs.items()]
            + ["- 終値で判定し、翌日の始値で約定する",
               "- 同じ日に損切りと利確の両方に届いたら、損切りが先とみなす",
               "- 「買って保有」は損切りをせず、投資上限まで買うため、他の戦略より投資額が大きい",
               "- 月間損失上限と3連敗での停止は、まだ反映していない（リスク管理の工程で実装）",
               "- 設定を変えて何度も試すと、偶然よい結果を選びやすくなる"]),
    ]
    return "\n\n".join(parts) + "\n"


def save(res, cfg, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "backtest.md").write_text(render(res, cfg), encoding="utf-8")
    # utf-8-sig: Excelで開いても文字化けしないようにする
    trades = pd.concat([t.assign(strategy=k) for k, t in res.trades.items() if len(t)])
    trades.to_csv(folder / "trades.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(res.pnl).to_csv(folder / "pnl.csv", index_label="date", encoding="utf-8-sig")
