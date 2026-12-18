"""
SQLite Database Manager for the AI-Powered Financial Analysis Platform.

Task 3 (15 points):
Creates the SQLite schema, loads processed stock data from Parquet,
creates indexes, and provides fast query helpers for downstream ML,
chatbot, and dashboard components.
"""

import os
import sqlite3
import sys
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import DB_PATH, PROCESSED_DATA_DIR


class DatabaseManager:
    """Manages SQLite database schema creation, data ingestion, and queries."""

    def __init__(self, db_path=None):
        """
        Initialize DatabaseManager.

        Args:
            db_path: Path to SQLite database file. Defaults to DB_PATH.
        """
        self.db_path = db_path or DB_PATH
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)

    def _connect(self):
        """Return a new SQLite connection."""
        return sqlite3.connect(self.db_path)

    def create_tables(self):
        """Create the stock_data table and supporting indexes."""
        create_table_sql = """
        CREATE TABLE IF NOT EXISTS stock_data (
            ticker TEXT NOT NULL,
            date DATETIME NOT NULL,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume INTEGER,
            ma_7 REAL,
            ma_30 REAL,
            ma_90 REAL,
            rsi REAL,
            volatility REAL,
            daily_return REAL,
            sharpe_ratio REAL,
            PRIMARY KEY (ticker, date)
        );
        """
        create_idx_ticker = (
            "CREATE INDEX IF NOT EXISTS idx_stock_ticker ON stock_data (ticker);"
        )
        create_idx_date = (
            "CREATE INDEX IF NOT EXISTS idx_stock_date ON stock_data (date);"
        )

        with self._connect() as conn:
            conn.execute(create_table_sql)
            conn.execute(create_idx_ticker)
            conn.execute(create_idx_date)
            conn.commit()
        print(f"  ✅ Database schema ready at {self.db_path}")

    def load_from_parquet(self, parquet_path=None):
        """
        Load processed stock data from a Parquet directory/file into SQLite.

        Args:
            parquet_path: Path to processed_stocks.parquet.

        Returns:
            int: Number of rows inserted/updated.
        """
        path = parquet_path or PROCESSED_DATA_DIR
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Parquet path not found: {path}. Run preprocessing first."
            )

        print(f"Loading processed data from {path} into SQLite...")
        df = pd.read_parquet(path)
        return self.load_from_dataframe(df)

    def load_from_dataframe(self, df):
        """
        Insert or replace stock rows from a Pandas DataFrame into SQLite.

        Args:
            df: Pandas DataFrame with processed stock columns.

        Returns:
            int: Number of rows written.
        """
        self.create_tables()

        data = df.copy()
        data.columns = [c.lower() for c in data.columns]
        data["date"] = pd.to_datetime(data["date"]).dt.strftime("%Y-%m-%d")

        expected_cols = [
            "ticker",
            "date",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "ma_7",
            "ma_30",
            "ma_90",
            "rsi",
            "volatility",
            "daily_return",
            "sharpe_ratio",
        ]
        data = data[expected_cols]

        insert_sql = """
        INSERT OR REPLACE INTO stock_data (
            ticker, date, open, high, low, close, volume,
            ma_7, ma_30, ma_90, rsi, volatility, daily_return, sharpe_ratio
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """

        rows = [tuple(x) for x in data.itertuples(index=False, name=None)]
        with self._connect() as conn:
            conn.executemany(insert_sql, rows)
            conn.commit()

        print(f"  ✅ Loaded {len(rows):,} rows into {self.db_path}")
        return len(rows)

    def get_stock_data(self, ticker, days=None, start_date=None, end_date=None):
        """
        Retrieve historical data for a specific ticker ordered chronologically.

        Args:
            ticker: Stock ticker symbol (case-insensitive).
            days: Optional limit to the most recent N trading days.
            start_date: Optional inclusive start date 'YYYY-MM-DD'.
            end_date: Optional inclusive end date 'YYYY-MM-DD'.

        Returns:
            pd.DataFrame
        """
        ticker = ticker.upper()
        params = [ticker]
        where_clauses = ["ticker = ?"]

        if start_date:
            where_clauses.append("date >= ?")
            params.append(start_date)
        if end_date:
            where_clauses.append("date <= ?")
            params.append(end_date)

        where_sql = " AND ".join(where_clauses)

        if days is not None:
            query = f"""
            SELECT * FROM (
                SELECT * FROM stock_data
                WHERE {where_sql}
                ORDER BY date DESC
                LIMIT ?
            ) sub
            ORDER BY date ASC;
            """
            params.append(int(days))
        else:
            query = f"""
            SELECT * FROM stock_data
            WHERE {where_sql}
            ORDER BY date ASC;
            """

        with self._connect() as conn:
            df = pd.read_sql_query(query, conn, params=params)
        return df

    def get_all_data(self):
        """Retrieve the entire stock_data table as a Pandas DataFrame."""
        query = "SELECT * FROM stock_data ORDER BY ticker ASC, date ASC;"
        with self._connect() as conn:
            return pd.read_sql_query(query, conn)

    def get_latest_prices(self):
        """
        Retrieve the most recent record for every ticker in the database.

        Returns:
            pd.DataFrame
        """
        query = """
        SELECT s.*
        FROM stock_data s
        INNER JOIN (
            SELECT ticker, MAX(date) AS max_date
            FROM stock_data
            GROUP BY ticker
        ) latest
        ON s.ticker = latest.ticker AND s.date = latest.max_date
        ORDER BY s.ticker ASC;
        """
        with self._connect() as conn:
            return pd.read_sql_query(query, conn)

    def get_all_tickers(self):
        """Return a sorted list of distinct tickers stored in the database."""
        query = "SELECT DISTINCT ticker FROM stock_data ORDER BY ticker ASC;"
        with self._connect() as conn:
            rows = conn.execute(query).fetchall()
        return [r[0] for r in rows]

    def get_summary_stats(self):
        """Return per-ticker row count, date span, and min/max/avg close."""
        query = """
        SELECT
            ticker,
            COUNT(*) AS row_count,
            MIN(date) AS start_date,
            MAX(date) AS end_date,
            ROUND(MIN(close), 2) AS min_close,
            ROUND(MAX(close), 2) AS max_close,
            ROUND(AVG(close), 2) AS avg_close
        FROM stock_data
        GROUP BY ticker
        ORDER BY ticker ASC;
        """
        with self._connect() as conn:
            return pd.read_sql_query(query, conn)

    def execute_query(self, query, params=None):
        """Execute an arbitrary read-only SQL query and return a DataFrame."""
        with self._connect() as conn:
            return pd.read_sql_query(query, conn, params=params or [])


def run_database_setup(db_path=None, parquet_path=None):
    """Orchestrate database creation and Parquet ingestion."""
    print("=" * 60)
    print("SQLITE DATABASE SETUP")
    print("=" * 60)

    db = DatabaseManager(db_path=db_path)
    db.create_tables()
    total_rows = db.load_from_parquet(parquet_path=parquet_path)

    print("\nDatabase Summary:")
    summary = db.get_summary_stats()
    print(summary.to_string(index=False))

    print("\nLatest Prices:")
    latest = db.get_latest_prices()[["ticker", "date", "close", "ma_7", "ma_30", "rsi"]]
    print(latest.to_string(index=False))
    print(f"\nTotal rows in SQLite: {total_rows:,}")
    print("=" * 60)
    return db


if __name__ == "__main__":
    run_database_setup()
