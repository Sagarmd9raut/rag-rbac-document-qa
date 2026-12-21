"""Thin SQLite helper. All SQL is parameterized (never string-formatted)."""
import sqlite3
from pathlib import Path

from flask import g, has_app_context

import config

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


def connect(path=None):
    """Open a standalone connection (used by seed.py, eval.py and the Flask request context)."""
    path = path or config.DATABASE_PATH
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def get_db():
    """Per-request connection stored on flask.g."""
    if not has_app_context():
        raise RuntimeError("get_db() needs a Flask app context; use connect() instead.")
    if "db" not in g:
        g.db = connect()
    return g.db


def close_db(_exc=None):
    conn = g.pop("db", None)
    if conn is not None:
        conn.close()


def init_db(conn=None):
    """Create tables if they do not exist (idempotent)."""
    own = conn is None
    conn = conn or connect()
    conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    conn.commit()
    if own:
        conn.close()


def query_one(conn, sql, params=()):
    return conn.execute(sql, params).fetchone()


def query_all(conn, sql, params=()):
    return conn.execute(sql, params).fetchall()


def execute(conn, sql, params=()):
    """Run a write statement, commit, and return lastrowid."""
    cur = conn.execute(sql, params)
    conn.commit()
    return cur.lastrowid


def init_app(app):
    app.teardown_appcontext(close_db)
