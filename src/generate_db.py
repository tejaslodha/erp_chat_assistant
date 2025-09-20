import pandas as pd
import sqlite3
from pathlib import Path

# Minimal, robust paths (relative to this file)
BASE = Path(__file__).resolve().parents[1]
CSV = BASE / "data" / "SampleSuperstore.csv"
DB = BASE / "db" / "erp_demo.db"

# Ensure parent directory for DB exists
DB.parent.mkdir(parents=True, exist_ok=True)

if not CSV.exists():
    raise FileNotFoundError(f"CSV not found: {CSV}")

# Read CSV (known to be Windows cp1252)
df = pd.read_csv(CSV, encoding="cp1252")

# Connect to SQLite and create the DB file if it doesn't exist
try:
    with sqlite3.connect(DB) as conn:
        df.to_sql("sales_orders", conn, if_exists="replace", index=False)
    print(f"Loaded {len(df)} rows into sales_orders table")
    print(f"Database saved to: {DB}")
except Exception as e:
    print(f"Error while creating database: {e}")