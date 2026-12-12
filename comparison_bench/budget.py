"""Persist subscription call reservations separately from dollar spending."""

from contextlib import closing
from pathlib import Path
import sqlite3
import time


DEFAULT_LEDGER = Path(__file__).resolve().parents[1] / ".runtime" / "comparison-budget.sqlite3"
DEFAULT_PRO_CAP = 40
PROJECT_LIMIT_USD = 600


def _connect(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=20)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS calls (
            call_id TEXT PRIMARY KEY, model TEXT NOT NULL, status TEXT NOT NULL,
            reserved_at REAL NOT NULL, input_tokens INTEGER, output_tokens INTEGER,
            cached_input_tokens INTEGER
        )
        """
    )
    return conn


def reserve(path, call_id, model, cap):
    with closing(_connect(path)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        count = conn.execute("SELECT COUNT(*) FROM calls").fetchone()[0]
        if count >= cap:
            raise RuntimeError(f"Subscription pilot cap reached ({count}/{cap} calls).")
        conn.execute(
            "INSERT INTO calls(call_id,model,status,reserved_at) VALUES (?,?,'reserved',?)",
            (call_id, model, time.time()),
        )


def finish(path, call_id, success, usage):
    with closing(_connect(path)) as conn, conn:
        conn.execute(
            """
            UPDATE calls SET status=?, input_tokens=?, output_tokens=?, cached_input_tokens=?
            WHERE call_id=? AND status='reserved'
            """,
            ("completed" if success else "failed", usage.get("input_tokens"),
             usage.get("output_tokens"), usage.get("cached_input_tokens"), call_id),
        )


def summary(path):
    with closing(_connect(path)) as conn:
        breakdown = conn.execute(
            """
            SELECT model, status, COUNT(*), SUM(input_tokens), SUM(output_tokens),
                SUM(cached_input_tokens)
            FROM calls GROUP BY model,status ORDER BY model,status
            """
        ).fetchall()
    return {
        "project_budget_usd": PROJECT_LIMIT_USD,
        "metered_api_requests_by_runner": 0,
        "subscription_calls_reserved": sum(row[2] for row in breakdown),
        "models": [
            {
                "model": model, "status": status, "calls": calls,
                "input_tokens_reported": input_tokens, "output_tokens_reported": output_tokens,
                "cached_input_tokens_reported": cached_tokens,
            }
            for model, status, calls, input_tokens, output_tokens, cached_tokens in breakdown
        ],
    }
