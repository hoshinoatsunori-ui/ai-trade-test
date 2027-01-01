import sqlite3
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

COLUMNS = ["open", "high", "low", "close", "volume"]
SCHEMA = """
CREATE TABLE IF NOT EXISTS candles (
  pair TEXT, timeframe TEXT, ts INTEGER,
  open REAL, high REAL, low REAL, close REAL, volume REAL,
  PRIMARY KEY (pair, timeframe, ts));
CREATE TABLE IF NOT EXISTS fees (
  pair TEXT PRIMARY KEY, maker REAL, taker REAL,
  fetched_at TEXT DEFAULT CURRENT_TIMESTAMP);
"""


class CandleStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.path)
        try:
            with conn:
                yield conn
        finally:
            conn.close()  # Windowsではファイルが掴まれたままになるため必ず閉じる

    def save_candles(self, pair, timeframe, df):
        rows = [
            (pair, timeframe, int(ts.timestamp() * 1000), *map(float, values))
            for ts, values in zip(df.index, df[COLUMNS].to_numpy())
        ]
        with self.connect() as c:
            c.executemany("INSERT OR REPLACE INTO candles VALUES (?,?,?,?,?,?,?,?)", rows)

    def load_candles(self, pair, timeframe):
        with self.connect() as c:
            df = pd.read_sql_query(
                "SELECT ts, open, high, low, close, volume FROM candles "
                "WHERE pair=? AND timeframe=? ORDER BY ts",
                c, params=(pair, timeframe), dtype=dict.fromkeys(COLUMNS, float),
            )
        df.index = pd.to_datetime(df.pop("ts"), unit="ms", utc=True).astype("datetime64[ns, UTC]")
        return df

    def save_fees(self, fees):
        with self.connect() as c:
            c.executemany(
                "INSERT OR REPLACE INTO fees (pair, maker, taker) VALUES (?,?,?)",
                [(p, f["maker"], f["taker"]) for p, f in fees.items()],
            )

    def load_taker_fee(self, pair):
        with self.connect() as c:
            row = c.execute("SELECT taker FROM fees WHERE pair=?", (pair,)).fetchone()
        return row[0] if row else None
