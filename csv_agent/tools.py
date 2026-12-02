"""The data side of the agent: load a CSV into SQLite and expose read-only tools.

The model never sees the file directly. Everything it knows about the data
comes back through these tools, so every fact it uses shows up in the run log.
"""
from __future__ import annotations

import csv
import re
import sqlite3
import time
from pathlib import Path

MAX_ROWS_RETURNED = 50      # rows shown to the model per query
QUERY_TIMEOUT_S = 5.0       # abort runaway queries (e.g. accidental cross joins)
LOW_CARDINALITY = 25        # list every distinct value when a column has at most this many


class ToolError(Exception):
    """An error the model should see and can recover from (bad SQL, wrong tool use)."""


def _table_name(path: Path) -> str:
    name = re.sub(r"\W+", "_", path.stem).strip("_").lower()
    return name if name and not name[0].isdigit() else f"t_{name}"


def _infer_type(values: list[str]) -> str:
    """INTEGER if every non-blank value parses as int, REAL if as float, else TEXT."""
    non_blank = [v for v in values if v != ""]
    if not non_blank:
        return "TEXT"
    try:
        for v in non_blank:
            int(v)
        return "INTEGER"
    except ValueError:
        pass
    try:
        for v in non_blank:
            float(v)
        return "REAL"
    except ValueError:
        return "TEXT"


def _convert(value: str, col_type: str):
    if value == "":
        return None  # blank cells become NULL; describe_table reports how many
    if col_type == "INTEGER":
        return int(value)
    if col_type == "REAL":
        return float(value)
    return value  # TEXT is stored exactly as in the file, whitespace included


class CsvDatabase:
    """One CSV file loaded into an in-memory, read-only SQLite table."""

    def __init__(self, csv_path: str | Path):
        self.path = Path(csv_path)
        self.table = _table_name(self.path)
        with self.path.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            header = next(reader)
            raw_rows = list(reader)
        self.columns = [h.strip() for h in header]
        self.types = {
            col: _infer_type([r[i] for r in raw_rows]) for i, col in enumerate(self.columns)
        }
        self.conn = sqlite3.connect(":memory:")
        cols_sql = ", ".join(f'"{c}" {self.types[c]}' for c in self.columns)
        self.conn.execute(f'CREATE TABLE "{self.table}" ({cols_sql})')
        placeholders = ", ".join("?" for _ in self.columns)
        self.conn.executemany(
            f'INSERT INTO "{self.table}" VALUES ({placeholders})',
            [[_convert(v, self.types[c]) for v, c in zip(r, self.columns)] for r in raw_rows],
        )
        self.conn.commit()
        self.conn.execute("PRAGMA query_only = ON")  # from here on, nothing can write
        self.row_count = len(raw_rows)

    # ------------------------------------------------------------------ tools

    def describe_table(self) -> dict:
        """Schema plus a profile of each column, so the model can spot messy data early."""
        cur = self.conn.cursor()
        profile = []
        for col in self.columns:
            q = f'"{col}"'
            nulls, distinct = cur.execute(
                f'SELECT SUM({q} IS NULL), COUNT(DISTINCT {q}) FROM "{self.table}"'
            ).fetchone()
            info = {"column": col, "type": self.types[col], "nulls": nulls, "distinct": distinct}
            if distinct <= LOW_CARDINALITY:
                # repr() keeps leading/trailing spaces visible: ' north' vs 'north'
                info["values"] = {
                    repr(v): n
                    for v, n in cur.execute(
                        f'SELECT {q}, COUNT(*) FROM "{self.table}" GROUP BY {q} ORDER BY 2 DESC'
                    )
                }
            else:
                lo, hi = cur.execute(f'SELECT MIN({q}), MAX({q}) FROM "{self.table}"').fetchone()
                info["min"], info["max"] = lo, hi
            profile.append(info)
        sample = cur.execute(f'SELECT * FROM "{self.table}" LIMIT 3').fetchall()
        return {
            "table": self.table,
            "row_count": self.row_count,
            "columns": profile,
            "sample_rows": [dict(zip(self.columns, r)) for r in sample],
            "notes": "Blank CSV cells are stored as NULL. TEXT values are stored exactly as in "
            "the file (case and surrounding spaces preserved). SQL dialect is SQLite.",
        }

    def run_sql(self, query: str) -> dict:
        """Run one read-only SELECT. Returns columns, up to MAX_ROWS_RETURNED rows, total count."""
        stripped = query.strip().rstrip(";").strip()
        if not re.match(r"(?is)^(select|with)\b", stripped):
            raise ToolError("Only a single SELECT (or WITH ... SELECT) statement is allowed.")
        deadline = time.monotonic() + QUERY_TIMEOUT_S
        self.conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
        try:
            cur = self.conn.execute(stripped)
            rows = cur.fetchall()
        except sqlite3.Error as e:
            msg = str(e)
            if msg == "interrupted":
                msg = f"query took longer than {QUERY_TIMEOUT_S}s and was stopped"
            raise ToolError(f"SQLite error: {msg}") from None
        finally:
            self.conn.set_progress_handler(None, 0)
        columns = [d[0] for d in cur.description] if cur.description else []
        return {
            "columns": columns,
            "rows": [list(r) for r in rows[:MAX_ROWS_RETURNED]],
            "total_rows": len(rows),
            "truncated": len(rows) > MAX_ROWS_RETURNED,
        }
