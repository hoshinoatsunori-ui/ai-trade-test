import argparse
import sys
from datetime import datetime, timezone

from .backtest.report import render, save
from .config import ROOT, load_config
from .market.data_fetcher import BitbankClient, BitbankError
from .market.quality import find_problems
from .market.store import CandleStore
from .pipeline import run_backtest


def fetch(store, cfg, client, this_year):
    for pair in cfg["pairs"]:
        for tf in cfg["data"]["timeframes"]:
            saved = store.load_candles(pair, tf)
            first = saved.index[-1].year if len(saved) else cfg["data"]["start_year"]
            for year in range(first, this_year + 1):
                store.save_candles(pair, tf, client.fetch_candles(pair, tf, year))
            df = store.load_candles(pair, tf)
            problems = find_problems(df, tf)
            span = f"{df.index[0]:%Y-%m-%d}〜{df.index[-1]:%Y-%m-%d}" if len(df) else "なし"
            print(f"{pair} {tf}: {len(df)}本（{span}）、問題 {len(problems)}件")
            for p in problems[:10]:
                print("  " + p)
    fees = {p: f for p, f in client.fetch_fees().items() if p in cfg["pairs"]}
    store.save_fees(fees)
    for p, f in fees.items():
        print(f"{p} 手数料: メイカー{f['maker']:.2%}、テイカー{f['taker']:.2%}")


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="AIトレード検証ツール（発注機能はありません）")
    parser.add_argument("command", choices=["fetch", "backtest"],
                        help="fetch: 価格と手数料を取得 / backtest: 学習と戦略の比較")
    args = parser.parse_args()
    cfg = load_config()
    store = CandleStore(ROOT / cfg["data"]["database"])
    try:
        if args.command == "fetch":
            fetch(store, cfg, BitbankClient(), datetime.now(timezone.utc).year)
        else:
            res = run_backtest(store, cfg)
            save(res, cfg, ROOT / "reports")
            print(render(res, cfg))
            print(f"保存先: {ROOT / 'reports'}")
    except (BitbankError, ValueError) as e:
        sys.exit(f"エラー: {e}")
