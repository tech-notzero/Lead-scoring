#!/usr/bin/env python3
"""
SQLite data layer for the Lead Scoring project.

- init_db() executes sql/schema.sql and bulk-loads data/leads.csv.
- run_query(name) executes a named section of sql/queries.sql and returns a
  pandas DataFrame, so the SQL file stays the single source of truth for
  KPI definitions (conversion rate, CAC, sales cycle, qualified leads).

CLI:
    python src/database.py             # build DB if missing, print KPIs
    python src/database.py --rebuild   # drop and reload from CSV
"""
from __future__ import annotations

import argparse
import re
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "leads.db"
SCHEMA_PATH = ROOT / "sql" / "schema.sql"
QUERIES_PATH = ROOT / "sql" / "queries.sql"
CSV_PATH = ROOT / "data" / "leads.csv"
OPEN_CSV_PATH = ROOT / "data" / "open_leads.csv"


def get_connection(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(csv_path: Path = CSV_PATH, db_path: Path = DB_PATH, force: bool = False) -> None:
    """Create the warehouse and load the generated CSV (idempotent)."""
    fresh = force or not Path(db_path).exists()
    if not fresh:
        with get_connection(db_path) as conn:
            fresh = conn.execute("SELECT COUNT(*) FROM leads").fetchone()[0] == 0

    if fresh:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        leads = pd.read_csv(csv_path, dtype={"lead_id": str})
        with get_connection(db_path) as conn:
            conn.executescript(SCHEMA_PATH.read_text())
            leads.to_sql("leads", conn, if_exists="append", index=False)
        print(f"Loaded {len(leads):,} leads into {db_path}")


def _load_queries() -> dict[str, str]:
    """Parse sql/queries.sql into {query_name: sql} sections."""
    text = QUERIES_PATH.read_text()
    parts = re.split(r"(?m)^--\s*name:\s*(\S+)\s*$", text)
    sections: dict[str, str] = {}
    for i in range(1, len(parts) - 1, 2):      # parts: [intro, name, body, name, body, ...]
        body = re.sub(r"(?m)^\s*--.*$", "", parts[i + 1]).strip().rstrip(";")
        sections[parts[i]] = body
    return sections


_QUERIES: dict[str, str] | None = None


def run_query(name: str, db_path: Path | str = DB_PATH) -> pd.DataFrame:
    """Run a named analytical query from sql/queries.sql."""
    global _QUERIES
    if _QUERIES is None:
        _QUERIES = _load_queries()
    if name not in _QUERIES:
        raise KeyError(f"Unknown query '{name}'. Available: {sorted(_QUERIES)}")
    init_db(db_path=db_path)
    with get_connection(db_path) as conn:
        return pd.read_sql(_QUERIES[name], conn)


def load_leads(db_path: Path | str = DB_PATH) -> pd.DataFrame:
    """Full closed-lead dataset for modeling / dashboards."""
    init_db(db_path=db_path)
    with get_connection(db_path) as conn:
        return pd.read_sql("SELECT * FROM leads ORDER BY lead_id", conn)


def load_open_leads(csv_path: Path = OPEN_CSV_PATH) -> pd.DataFrame:
    """Open pipeline (outcome unknown) used for the prioritization demo."""
    return pd.read_csv(csv_path, dtype={"lead_id": str})


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the SQLite lead warehouse")
    ap.add_argument("--rebuild", action="store_true", help="drop and reload from CSV")
    args = ap.parse_args()

    init_db(force=args.rebuild)
    kpis = run_query("kpi_overview").iloc[0]
    print("\nKPI overview (SQL):")
    for k, v in kpis.items():
        print(f"  {k:28s} {v}")


if __name__ == "__main__":
    main()
