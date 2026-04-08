from __future__ import annotations

import os

import pytest

from main import load_env_file, search_db_context


def _get_live_connection():
    psycopg = pytest.importorskip("psycopg")
    load_env_file()

    try:
        return psycopg.connect(
            dbname=os.getenv("DB_NAME", "").strip(),
            user=os.getenv("DB_USER", "").strip(),
            password=os.getenv("DB_PASSWORD", "").strip(),
            host=os.getenv("DB_HOST", "").strip(),
            port=os.getenv("DB_PORT", "").strip(),
            sslmode=os.getenv("DB_SSLMODE", "require").strip() or "require",
        )
    except Exception as exc:
        pytest.skip(f"Live database is not available: {exc}")


def _get_configured_columns() -> set[str]:
    with _get_live_connection() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_schema = %s AND table_name = %s
            ORDER BY ordinal_position
            """,
            (
                os.getenv("DB_SCHEMA", "public").strip() or "public",
                os.getenv("DB_TABLE", "").strip(),
            ),
        )
        columns = {row[0] for row in cursor.fetchall()}

    if not columns:
        pytest.skip(
            "Configured DB table was not found. "
            f"Expected {os.getenv('DB_SCHEMA', 'public')}.{os.getenv('DB_TABLE', '')}."
        )
    return columns


def test_live_db_table_has_required_columns() -> None:
    columns = _get_configured_columns()
    assert "bank_name" in columns
    assert "loan_type" in columns
    assert "min_interest_rate" in columns or "interest_rate" in columns
    assert "max_interest_rate" in columns or "interest_rate" in columns
    assert "terms_conditions" in columns or "policy_text" in columns or "description" in columns


def test_search_db_context_runs_against_live_db() -> None:
    _get_configured_columns()
    with _get_live_connection():
        result = search_db_context("lowest interest car loan", limit=5)

    assert result["strategy"] in {"none", "hybrid"}
    assert isinstance(result["items"], list)
    assert "context" in result
    assert "debug" in result
