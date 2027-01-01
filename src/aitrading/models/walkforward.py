"""ウォークフォワード検証。過去だけで学習し、次の期間を予測することを繰り返す。"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit


@dataclass
class WalkForwardResult:
    predictions: dict  # 銘柄 -> DataFrame(prob_*, expected_return)。すべて未学習期間の予測
    auc: dict  # 予測日数 -> AUC（全銘柄）
    pair_auc: dict  # 銘柄 -> 予測日数ごとのAUCの平均
    importance: pd.Series


def make_model(name):
    # 日足は数千行しかないため、過学習を抑えた小さな木を使う（仮の値、調整はしていない）
    common = dict(n_estimators=200, learning_rate=0.03, max_depth=3, subsample=0.8,
                  colsample_bytree=0.7, reg_lambda=5.0, random_state=0, n_jobs=1)
    if name == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(**common, num_leaves=7, min_child_samples=40, subsample_freq=1,
                              deterministic=True, force_row_wise=True, verbose=-1)
    if name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(**common, min_child_weight=10)
    raise ValueError(f"未対応のモデル: {name}")


def future_return(close, days):
    return close.shift(-days) / close - 1


def splits(n, min_train, test_days, gap):
    folds = (n - min_train - gap) // test_days
    if folds < 2:
        raise ValueError(
            f"データが不足しています: {n}日分。最低{min_train + gap + 2 * test_days}日必要です"
        )
    return list(TimeSeriesSplit(n_splits=folds, test_size=test_days, gap=gap).split(np.arange(n)))


def walk_forward(panel, model, horizons, min_train_days, test_days):
    """panel: 銘柄 -> (日足, 特徴量)。全銘柄をまとめて学習する。"""
    days = None
    for _, feats in panel.values():
        valid = feats.dropna().index
        days = valid if days is None else days.intersection(valid)
    targets = {p: {h: future_return(d["close"], h) for h in horizons} for p, (d, _) in panel.items()}
    predictions = {p: [] for p in panel}
    importances = []

    for train, test in splits(len(days), min_train_days, test_days, gap=max(horizons)):
        train_days, test_days_ = days[train], days[test]
        fold = {p: pd.DataFrame(index=test_days_) for p in panel}
        for h in horizons:
            x = pd.concat([f.loc[train_days] for _, f in panel.values()])
            r = np.concatenate([targets[p][h].loc[train_days].to_numpy() for p in panel])
            up = r > 0
            if up.all() or not up.any():
                raise ValueError("学習期間の値動きが一方向のみで、学習できません")
            clf = make_model(model).fit(x, up.astype(int))
            importances.append(pd.Series(clf.feature_importances_, index=x.columns, dtype=float))
            gain, loss = r[up].mean(), r[~up].mean()
            for p, (_, feats) in panel.items():
                prob = clf.predict_proba(feats.loc[test_days_])[:, 1]
                fold[p][f"prob_{h}"] = prob
                # 1日あたりに直した期待収益（上昇時と下落時の平均幅は学習期間の実績）
                fold[p][f"daily_{h}"] = (prob * gain + (1 - prob) * loss) / h
        for p in panel:
            predictions[p].append(fold[p])

    middle = sorted(horizons)[len(horizons) // 2]
    for p in panel:
        df = pd.concat(predictions[p])
        daily_cols = [f"daily_{h}" for h in horizons]
        # 3つの期間の平均を、中央の日数（10日）保有したときの期待収益に直す
        df["expected_return"] = df[daily_cols].mean(axis=1) * middle
        predictions[p] = df.drop(columns=daily_cols)

    def auc(pairs, h):
        y = pd.concat([targets[p][h].loc[predictions[p].index] for p in pairs]).to_numpy()
        s = np.concatenate([predictions[p][f"prob_{h}"] for p in pairs])
        known = ~np.isnan(y)
        up = y[known] > 0
        return float(roc_auc_score(up, s[known])) if 0 < up.sum() < len(up) else float("nan")

    return WalkForwardResult(
        predictions=predictions,
        auc={h: auc(list(panel), h) for h in horizons},
        pair_auc={p: float(np.mean([auc([p], h) for h in horizons])) for p in panel},
        importance=pd.concat(importances, axis=1).mean(axis=1).sort_values(ascending=False),
    )
