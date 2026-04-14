from __future__ import annotations

import atexit
import logging
import os
from typing import Any
from urllib.parse import parse_qsl, quote, urlencode, urlsplit, urlunsplit

from app.config import DB_TEXT_TYPES, load_env_file
from app.utils.text import canonicalize_column_name

DB_CONNECTION_POOL: Any | None = None
DB_POOL_CLEANUP_REGISTERED = False
TABLE_METADATA_CACHE: dict[str, dict[str, Any]] = {}
DEFAULT_DB_HOST = "localhost"
DEFAULT_DB_PORT = "5432"
DEFAULT_DB_NAME = "postgres"
DEFAULT_DB_USER = "postgres"
DEFAULT_DB_SSLMODE = "disable"
LOGGER = logging.getLogger(__name__)


def build_database_url(
    *,
    dbname: str,
    user: str,
    password: str,
    host: str,
    port: str,
    sslmode: str,
) -> str:
    encoded_user = quote(user, safe="")
    encoded_password = quote(password, safe="")
    encoded_dbname = quote(dbname, safe="")
    return (
        f"postgresql://{encoded_user}:{encoded_password}@{host}:{port}/{encoded_dbname}"
        f"?{urlencode({'sslmode': sslmode})}"
    )


def ensure_sslmode_in_db_url(database_url: str, sslmode: str) -> str:
    parsed_url = urlsplit(database_url)
    query_params = dict(parse_qsl(parsed_url.query, keep_blank_values=True))
    query_params["sslmode"] = sslmode
    return urlunsplit(
        (
            parsed_url.scheme,
            parsed_url.netloc,
            parsed_url.path,
            urlencode(query_params),
            parsed_url.fragment,
        )
    )


def get_db_settings() -> dict[str, str]:
    load_env_file()
    dbname = os.getenv("DB_NAME", DEFAULT_DB_NAME).strip() or DEFAULT_DB_NAME
    user = os.getenv("DB_USER", DEFAULT_DB_USER).strip() or DEFAULT_DB_USER
    password = os.getenv("DB_PASSWORD", "").strip()
    host = os.getenv("DB_HOST", DEFAULT_DB_HOST).strip() or DEFAULT_DB_HOST
    port = os.getenv("DB_PORT", DEFAULT_DB_PORT).strip() or DEFAULT_DB_PORT
    sslmode = os.getenv("DB_SSLMODE", DEFAULT_DB_SSLMODE).strip() or DEFAULT_DB_SSLMODE
    configured_database_url = (
        os.getenv("DATABASE_URL", "").strip() or os.getenv("DB_URL", "").strip()
    )
    database_url = (
        ensure_sslmode_in_db_url(configured_database_url, sslmode)
        if configured_database_url
        else build_database_url(
            dbname=dbname,
            user=user,
            password=password,
            host=host,
            port=port,
            sslmode=sslmode,
        )
    )
    return {
        "dbname": dbname,
        "user": user,
        "password": password,
        "host": host,
        "port": port,
        "sslmode": sslmode,
        "schema": os.getenv("DB_SCHEMA", "public").strip() or "public",
        "table": os.getenv("DB_TABLE", "").strip(),
        "embedding_column": os.getenv("EMBEDDING_COLUMN", "embedding").strip(),
        "database_url": database_url,
    }


def db_enabled() -> bool:
    settings = get_db_settings()
    required = ["dbname", "user", "password", "host", "port", "table"]
    return all(settings[key] for key in required)


def build_db_conninfo(settings: dict[str, str]) -> str:
    return settings["database_url"]


def close_db_connection_pool() -> None:
    global DB_CONNECTION_POOL

    if DB_CONNECTION_POOL is not None:
        DB_CONNECTION_POOL.close()
        DB_CONNECTION_POOL = None


def get_duplicate_embedding_rows(
    connection: Any,
    schema_name: str,
    table_name: str,
    embedding_column: str,
) -> list[tuple[str, str, int]]:
    from psycopg import sql

    query = sql.SQL(
        """
        SELECT bank_name, loan_type, dup_count
        FROM (
            SELECT
                bank_name,
                loan_type,
                COUNT(*) OVER (PARTITION BY {embedding_column}::text) AS dup_count
            FROM {schema}.{table}
            WHERE {embedding_column} IS NOT NULL
        ) duplicate_embeddings
        WHERE dup_count > 1
        ORDER BY dup_count DESC, bank_name ASC, loan_type ASC
        """
    ).format(
        embedding_column=sql.Identifier(embedding_column),
        schema=sql.Identifier(schema_name),
        table=sql.Identifier(table_name),
    )

    with connection.cursor() as cursor:
        cursor.execute(query)
        rows = cursor.fetchall()

    return [
        (str(bank_name), str(loan_type), int(dup_count))
        for bank_name, loan_type, dup_count in rows
    ]


def warn_if_duplicate_embeddings(pool: Any, settings: dict[str, str]) -> None:
    try:
        with pool.connection() as connection:
            metadata = get_table_metadata(connection, settings["schema"], settings["table"])
            embedding_column = metadata.get("embedding_column")
            if not embedding_column:
                return
            duplicate_rows = get_duplicate_embedding_rows(
                connection,
                settings["schema"],
                settings["table"],
                embedding_column,
            )
    except Exception as exc:
        LOGGER.warning("Duplicate embedding check skipped: %s", exc)
        return

    if not duplicate_rows:
        return

    bank_names = ", ".join(
        dict.fromkeys(
            f"{bank_name} ({loan_type})"
            for bank_name, loan_type, _dup_count in duplicate_rows
        )
    )
    LOGGER.warning("Duplicate embeddings detected for: %s", bank_names)


def initialize_db_connection_pool() -> Any | None:
    global DB_CONNECTION_POOL, DB_POOL_CLEANUP_REGISTERED

    if DB_CONNECTION_POOL is not None:
        return DB_CONNECTION_POOL
    if not db_enabled():
        return None

    from psycopg_pool import ConnectionPool

    settings = get_db_settings()
    DB_CONNECTION_POOL = ConnectionPool(
        conninfo=build_db_conninfo(settings),
        min_size=2,
        max_size=10,
        open=True,
    )

    if not DB_POOL_CLEANUP_REGISTERED:
        atexit.register(close_db_connection_pool)
        DB_POOL_CLEANUP_REGISTERED = True

    warn_if_duplicate_embeddings(DB_CONNECTION_POOL, settings)

    return DB_CONNECTION_POOL


def get_db_connection_pool() -> Any:
    pool = initialize_db_connection_pool()
    if pool is None:
        raise RuntimeError("Database connection pool is not configured.")
    return pool


def get_table_columns(connection: Any, schema_name: str, table_name: str) -> list[dict[str, str]]:
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT column_name, data_type, udt_name
            FROM information_schema.columns
            WHERE table_schema = %s AND table_name = %s
            ORDER BY ordinal_position
            """,
            (schema_name, table_name),
        )
        rows = cursor.fetchall()

    return [
        {"name": row[0], "data_type": row[1], "udt_name": row[2]}
        for row in rows
    ]


def find_preferred_column(
    columns: list[dict[str, str]], candidates: tuple[str, ...]
) -> str | None:
    columns_by_key = {
        canonicalize_column_name(column["name"]): column["name"]
        for column in columns
    }

    for candidate in candidates:
        match = columns_by_key.get(canonicalize_column_name(candidate))
        if match:
            return match

    return None


def get_table_metadata(
    connection: Any, schema_name: str, table_name: str
) -> dict[str, Any]:
    cached_metadata = TABLE_METADATA_CACHE.get(table_name)
    if cached_metadata is not None:
        return cached_metadata

    columns = get_table_columns(connection, schema_name, table_name)
    configured_embedding_column = os.getenv("EMBEDDING_COLUMN", "").strip()
    embedding_candidates = tuple(
        dict.fromkeys(
            candidate
            for candidate in (
                configured_embedding_column,
                "embedding_bge_m3",
                "embedding",
            )
            if candidate
        )
    )
    searchable_columns = [
        column["name"]
        for column in columns
        if column["data_type"] in DB_TEXT_TYPES
        and canonicalize_column_name(column["name"]) not in {"id", "embedding"}
    ]
    embedding_column = find_preferred_column(columns, embedding_candidates)
    metadata = {
        "columns": columns,
        "searchable_columns": searchable_columns,
        "bank_column": find_preferred_column(
            columns,
            ("bank_name", "bank", "lender_name", "institution_name"),
        ),
        "loan_type_column": find_preferred_column(
            columns,
            ("loan_type", "loan_category", "product_type", "type", "category"),
        ),
        "description_column": find_preferred_column(
            columns,
            (
                "description",
                "details",
                "summary",
                "loan_description",
                "policy_text",
                "terms_conditions",
                "repayment_policy",
            ),
        ),
        "interest_rate_column": find_preferred_column(
            columns,
            ("interest_rate", "rate_of_interest", "roi"),
        ),
        "interest_rate_min_column": find_preferred_column(
            columns,
            ("interest_rate_min", "min_interest_rate"),
        ),
        "interest_rate_max_column": find_preferred_column(
            columns,
            ("interest_rate_max", "max_interest_rate"),
        ),
        "min_amount_column": find_preferred_column(columns, ("min_amount",)),
        "max_amount_column": find_preferred_column(columns, ("max_amount",)),
        "processing_fee_column": find_preferred_column(columns, ("processing_fee",)),
        "min_tenure_column": find_preferred_column(columns, ("min_tenure",)),
        "max_tenure_column": find_preferred_column(columns, ("max_tenure",)),
        "min_cibil_score_column": find_preferred_column(columns, ("min_cibil_score",)),
        "repayment_policy_column": find_preferred_column(columns, ("repayment_policy",)),
        "preclosure_charges_column": find_preferred_column(columns, ("preclosure_charges",)),
        "terms_conditions_column": find_preferred_column(columns, ("terms_conditions",)),
        "contact_person_column": find_preferred_column(columns, ("contact_person",)),
        "contact_phone_column": find_preferred_column(columns, ("contact_phone",)),
        "contact_email_column": find_preferred_column(columns, ("contact_email",)),
        "status_column": find_preferred_column(
            columns,
            ("status", "decision", "approval_status", "approval", "disposition"),
        ),
        "embedding_column": embedding_column,
    }
    TABLE_METADATA_CACHE[table_name] = metadata
    return metadata
