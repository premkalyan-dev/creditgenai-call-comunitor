from __future__ import annotations

import atexit
import argparse
import base64
import io
import json
import logging
import os
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from openai import APIStatusError, OpenAI
import requests
from flask import Flask, jsonify, render_template, request
from prompt import (
    DB_UNAVAILABLE_RESPONSE,
    NO_DB_FALLBACK_RESPONSE,
    SYSTEM_PROMPT,
    USER_PROMPT_TEMPLATE,
)
from tts import DEFAULT_TTS_MIME_TYPE, get_tts_settings, speak


DEFAULT_WHISPER_MODEL = "base"
DEFAULT_LLM_MODEL = "gpt-5-nano-2025-08-07"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5001
DEFAULT_WHISPER_LANGUAGE = ""
DEFAULT_WHISPER_BEAM_SIZE = 1
DEFAULT_DB_LIMIT = 5
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-m3"
MIN_EMBEDDING_SIMILARITY = 0.65
MAX_HYBRID_MATCHES = 5
TRUTHY_VALUES = {"1", "true", "yes", "on"}
GREETING_RESPONSE = "Hello! How can I assist you with loan information today?"
DB_TEXT_TYPES = {
    "text",
    "character varying",
    "character",
    "varchar",
    "json",
    "jsonb",
}
LOAN_TYPE_PATTERNS: dict[str, tuple[str, ...]] = {
    "Car Loan": ("car loan", "auto loan", "vehicle loan", "car", "auto", "vehicle"),
    "Home Loan": ("home loan", "housing loan", "mortgage loan", "home", "housing", "mortgage"),
    "Personal Loan": ("personal loan", "personal"),
    "Education Loan": ("education loan", "student loan", "education", "student"),
    "Business Loan": ("business loan", "msme loan", "working capital loan", "business", "msme"),
    "Gold Loan": ("gold loan", "gold"),
}
POLICY_QUERY_KEYWORDS = (
    "policy",
    "policies",
    "charge",
    "charges",
    "rule",
    "rules",
    "repayment",
    "preclosure",
    "foreclosure",
    "prepayment",
    "prepay",
    "terms",
    "conditions",
)
COMPARISON_QUERY_KEYWORDS = (
    "compare",
    "comparison",
    "vs",
    "versus",
    "difference",
)
BANK_ALIAS_STOPWORDS = {
    "and",
    "bank",
    "co",
    "company",
    "corp",
    "corporation",
    "financial",
    "finance",
    "limited",
    "ltd",
    "of",
    "services",
    "service",
    "the",
}
DISAPPROVED_MARKERS = {
    "disapproved",
    "declined",
    "rejected",
    "denied",
    "not approved",
}
GREETING_PATTERNS = (
    r"hi",
    r"hello",
    r"hey",
    r"good morning",
    r"good afternoon",
    r"good evening",
    r"greetings",
)
LOAN_QUERY_KEYWORDS = (
    "loan",
    "emi",
    "interest",
    "rate",
    "policy",
    "eligibility",
    "bank",
    "mortgage",
    "finance",
    "tenure",
)
LOW_INTEREST_QUERY_PATTERNS = (
    "low interest",
    "lowest interest",
    "cheap",
    "best rate",
)
LOW_CIBIL_QUERY_PATTERNS = (
    "low cibil",
    "poor cibil",
    "bad cibil",
    "low credit score",
)
AMOUNT_UNIT_MULTIPLIERS: dict[str, float] = {
    "k": 1_000.0,
    "thousand": 1_000.0,
    "lakh": 100_000.0,
    "lakhs": 100_000.0,
    "lac": 100_000.0,
    "lacs": 100_000.0,
    "m": 1_000_000.0,
    "million": 1_000_000.0,
    "crore": 10_000_000.0,
    "crores": 10_000_000.0,
    "cr": 10_000_000.0,
}
LOGGER = logging.getLogger(__name__)
DB_CONNECTION_POOL: Any | None = None
DB_POOL_CLEANUP_REGISTERED = False
TABLE_METADATA_CACHE: dict[str, dict[str, Any]] = {}
embedding_model: Any | None = None
EMBEDDING_MODEL_INITIALIZED = False
EMBEDDING_MODEL_LOAD_ERROR: str | None = None


def load_env_file(env_path: str = ".env") -> None:
    path = Path(env_path)
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def getenv_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in TRUTHY_VALUES


def normalize_space(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def normalize_text(value: str) -> str:
    return normalize_space(value).lower()


def clean_query(query: str) -> str:
    return normalize_text(query)


def clamp_result_limit(limit: Any) -> int:
    try:
        parsed_limit = int(limit)
    except (TypeError, ValueError):
        parsed_limit = MAX_HYBRID_MATCHES
    return max(1, min(parsed_limit, MAX_HYBRID_MATCHES))


def configure_embedding_runtime() -> bool:
    os.environ.setdefault(
        "HF_HUB_ETAG_TIMEOUT",
        os.getenv("EMBEDDING_DOWNLOAD_TIMEOUT", "60").strip() or "60",
    )
    os.environ.setdefault(
        "HF_HUB_DOWNLOAD_TIMEOUT",
        os.getenv("EMBEDDING_DOWNLOAD_TIMEOUT", "60").strip() or "60",
    )
    return getenv_bool("EMBEDDING_LOCAL_ONLY", False)


def extract_min_interest(rate_str: Any) -> float | None:
    """
    Extract the minimum numeric interest rate from a string.

    Examples:
        "8.40% - 9.15%" -> 8.4
        "9%" -> 9.0
        None -> None
    """
    if rate_str is None:
        return None

    text = normalize_space(str(rate_str))
    if not text:
        return None

    match = re.search(r"(\d+(?:\.\d+)?)\s*%", text)
    if match is None:
        match = re.search(r"(\d+(?:\.\d+)?)", text)
    if match is None:
        return None

    try:
        return float(match.group(1))
    except (TypeError, ValueError):
        return None


def coerce_interest_rate_min(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def sanitize_record_for_llm(record: dict[str, Any]) -> dict[str, str]:
    return {
        "bank_name": normalize_space(str(record.get("bank_name") or "Not available")),
        "loan_type": normalize_space(str(record.get("loan_type") or "Not available")),
        "interest_rate": normalize_space(
            str(record.get("interest_rate") or "Not available")
        ),
    }


def build_cleaned_records(
    records: list[dict[str, Any]],
    limit: int = MAX_HYBRID_MATCHES,
) -> list[dict[str, str]]:
    effective_limit = clamp_result_limit(limit)
    return [
        sanitize_record_for_llm(record)
        for record in records[:effective_limit]
    ]


def format_compact_record_line(record: dict[str, Any]) -> str:
    cleaned = sanitize_record_for_llm(record)
    return (
        f"{cleaned['bank_name']} | "
        f"{cleaned['loan_type']} | "
        f"{cleaned['interest_rate']}"
    )


def should_apply_interest_sort(query: str) -> bool:
    cleaned_query = clean_query(query)
    return any(pattern in cleaned_query for pattern in LOW_INTEREST_QUERY_PATTERNS)


def detect_query_type(query: str) -> str:
    cleaned_query = clean_query(query)
    if not cleaned_query:
        return "loan_query"

    if any(keyword in cleaned_query for keyword in LOAN_QUERY_KEYWORDS):
        return "loan_query"

    greeting_pattern = r"^(?:" + "|".join(GREETING_PATTERNS) + r")(?:[\s,!.]*(?:there|team|sir|madam|buddy|friend))?$"
    if re.fullmatch(greeting_pattern, cleaned_query):
        return "greeting"

    return "loan_query"


def canonicalize_column_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a local Whisper + OpenAI voice assistant web app."
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help="Host address for the local web server.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help="Port for the local web server.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Run the Flask server in debug mode.",
    )
    parser.add_argument(
        "--rag-debug",
        action="store_true",
        default=getenv_bool("RAG_DEBUG", False),
        help="Include DB context markers in the final reply.",
    )
    parser.add_argument(
        "--whisper-model",
        default=os.getenv("WHISPER_MODEL", DEFAULT_WHISPER_MODEL),
        help="Local Whisper model size for faster-whisper, for example tiny/base/small.",
    )
    parser.add_argument(
        "--whisper-language",
        default=os.getenv("WHISPER_LANGUAGE", DEFAULT_WHISPER_LANGUAGE),
        help="Optional fixed Whisper language such as en for faster transcription.",
    )
    parser.add_argument(
        "--whisper-device",
        default=os.getenv("WHISPER_DEVICE", "cpu"),
        choices=["cpu", "cuda", "auto"],
        help="Device used by Whisper.",
    )
    parser.add_argument(
        "--compute-type",
        default=os.getenv("WHISPER_COMPUTE_TYPE", "int8"),
        help="Whisper compute type, for example int8, float16, float32.",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=int(os.getenv("WHISPER_BEAM_SIZE", str(DEFAULT_WHISPER_BEAM_SIZE))),
        help="Whisper beam size. Lower values are usually faster.",
    )
    parser.add_argument(
        "--model",
        default=os.getenv(
            "OPENAI_LLM_MODEL",
            os.getenv("OPENROUTER_MODEL", DEFAULT_LLM_MODEL),
        ),
        help="OpenAI model name.",
    )
    parser.add_argument(
        "--api-url",
        default="",
        help="Legacy option. The OpenAI SDK handles its own API base URL.",
    )
    return parser.parse_args()


def extract_message_text(message_content: Any) -> str:
    if isinstance(message_content, str):
        return message_content.strip()

    if isinstance(message_content, list):
        parts: list[str] = []
        for item in message_content:
            if isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text", "").strip()
                if text:
                    parts.append(text)
        return " ".join(parts).strip()

    return ""


def get_db_settings() -> dict[str, str]:
    return {
        "dbname": os.getenv("DB_NAME", "").strip(),
        "user": os.getenv("DB_USER", "").strip(),
        "password": os.getenv("DB_PASSWORD", "").strip(),
        "host": os.getenv("DB_HOST", "").strip(),
        "port": os.getenv("DB_PORT", "").strip(),
        "sslmode": os.getenv("DB_SSLMODE", "prefer").strip() or "prefer",
        "schema": os.getenv("DB_SCHEMA", "public").strip() or "public",
        "table": os.getenv("DB_TABLE", "").strip(),
        "embedding_column": os.getenv("EMBEDDING_COLUMN", "embedding").strip(),
    }


def db_enabled() -> bool:
    settings = get_db_settings()
    required = ["dbname", "user", "password", "host", "port", "table"]
    return all(settings[key] for key in required)


def build_db_conninfo(settings: dict[str, str]) -> str:
    from psycopg.conninfo import make_conninfo

    return make_conninfo(
        dbname=settings["dbname"],
        user=settings["user"],
        password=settings["password"],
        host=settings["host"],
        port=settings["port"],
        sslmode=settings["sslmode"],
    )


def close_db_connection_pool() -> None:
    global DB_CONNECTION_POOL

    if DB_CONNECTION_POOL is not None:
        DB_CONNECTION_POOL.close()
        DB_CONNECTION_POOL = None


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


def detect_intent(query: str) -> str | None:
    cleaned_query = clean_query(query)
    best_match: tuple[int, int, str] | None = None

    for canonical, phrases in LOAN_TYPE_PATTERNS.items():
        for phrase in phrases:
            position = cleaned_query.find(phrase)
            if position == -1:
                continue

            candidate = (position, -len(phrase), canonical)
            if best_match is None or candidate < best_match:
                best_match = candidate

    if best_match is None:
        return None
    return best_match[2]


def query_contains_phrase(cleaned_query: str, phrase: str) -> bool:
    normalized_phrase = clean_query(phrase)
    if not normalized_phrase:
        return False
    return re.search(rf"\b{re.escape(normalized_phrase)}\b", cleaned_query) is not None


def detect_loan_types(query: str) -> list[str]:
    cleaned_query = clean_query(query)
    detected: list[str] = []

    for canonical, phrases in LOAN_TYPE_PATTERNS.items():
        if any(query_contains_phrase(cleaned_query, phrase) for phrase in phrases):
            detected.append(canonical)

    return detected


def extract_cibil_score(query: str) -> int | None:
    cleaned_query = clean_query(query)
    extracted_value: int | None = None
    patterns = (
        r"\b(?:cibil|credit score)\D{0,12}(\d{3})\b",
        r"\b(\d{3})\D{0,12}(?:cibil|credit score)\b",
    )
    for pattern in patterns:
        match = re.search(pattern, cleaned_query)
        if match is None:
            continue
        try:
            score = int(match.group(1))
        except (TypeError, ValueError):
            continue
        if 300 <= score <= 900:
            extracted_value = score
            break
    print("=== CIBIL EXTRACTION ===")
    print(f"Input query: {query}")
    print(f"Extracted CIBIL value: {extracted_value}")
    print(f"Type: {type(extracted_value)}")
    return extracted_value


def extract_requested_amount(query: str) -> float | None:
    cleaned_query = clean_query(query)

    unit_match = re.search(
        r"\b(\d+(?:\.\d+)?)\s*(k|thousand|lakh|lakhs|lac|lacs|m|million|crore|crores|cr)\b",
        cleaned_query,
    )
    if unit_match is not None:
        value = float(unit_match.group(1))
        multiplier = AMOUNT_UNIT_MULTIPLIERS.get(unit_match.group(2), 1.0)
        return value * multiplier

    currency_match = re.search(
        "\\b(?:rs\\.?|inr)\\s*(\\d[\\d,]*(?:\\.\\d+)?)\\b|\\u20b9\\s*(\\d[\\d,]*(?:\\.\\d+)?)",
        cleaned_query,
    )
    if currency_match is None:
        return None

    raw_amount = currency_match.group(1) or currency_match.group(2) or ""
    try:
        return float(raw_amount.replace(",", ""))
    except ValueError:
        return None


def detect_offer_preferences(cleaned_query: str) -> list[str]:
    preferences: list[str] = []
    if should_apply_interest_sort(cleaned_query):
        preferences.append("low_interest")
    if any(pattern in cleaned_query for pattern in LOW_CIBIL_QUERY_PATTERNS):
        preferences.append("low_cibil")
    if any(term in cleaned_query for term in ("high amount", "maximum amount", "max amount")):
        preferences.append("high_amount")
    return preferences


def detect_response_intent(cleaned_query: str) -> str:
    if any(query_contains_phrase(cleaned_query, keyword) for keyword in COMPARISON_QUERY_KEYWORDS):
        return "comparison"
    if any(query_contains_phrase(cleaned_query, keyword) for keyword in POLICY_QUERY_KEYWORDS):
        return "policy"
    return "basic"


def should_include_policy_fields(cleaned_query: str, intent_type: str) -> bool:
    if intent_type == "policy":
        return True
    return any(
        query_contains_phrase(cleaned_query, keyword)
        for keyword in POLICY_QUERY_KEYWORDS
    )


def detect_query_intent(cleaned_query: str) -> dict[str, Any]:
    detected_loan_type = detect_intent(cleaned_query)
    return {
        "cleaned_query": cleaned_query,
        "loan_types": [detected_loan_type] if detected_loan_type else [],
        "apply_interest_sort": should_apply_interest_sort(cleaned_query),
    }


def detect_bank_mentions(
    connection: Any,
    settings: dict[str, str],
    metadata: dict[str, Any],
    cleaned_query: str,
) -> list[str]:
    bank_column = metadata["bank_column"]
    if not bank_column or not cleaned_query:
        return []

    try:
        from psycopg import sql
    except ImportError:
        return []

    query_sql = sql.SQL(
        """
        SELECT DISTINCT TRIM({bank_column}::text) AS bank_name
        FROM {schema}.{table}
        WHERE {bank_column} IS NOT NULL
          AND TRIM({bank_column}::text) <> ''
        """
    ).format(
        bank_column=sql.Identifier(bank_column),
        schema=sql.Identifier(settings["schema"]),
        table=sql.Identifier(settings["table"]),
    )

    with connection.cursor() as cursor:
        cursor.execute(query_sql)
        rows = cursor.fetchall()

    def bank_aliases(bank_name: str) -> set[str]:
        normalized_name = clean_query(bank_name)
        aliases = {normalized_name, normalized_name.replace(" ", "")}

        primary_terms = [term for term in normalized_name.split() if term]
        if primary_terms and primary_terms[0] not in BANK_ALIAS_STOPWORDS:
            aliases.add(primary_terms[0])

        without_bank = normalize_space(re.sub(r"\bbank\b", "", normalized_name)).strip()
        if without_bank:
            aliases.add(without_bank)
            aliases.add(without_bank.replace(" ", ""))

        acronym_terms = [
            term
            for term in re.findall(r"[a-z0-9]+", normalized_name)
            if term not in BANK_ALIAS_STOPWORDS
        ]
        if acronym_terms:
            aliases.add("".join(term[0] for term in acronym_terms))
            aliases.add(" ".join(acronym_terms))

        return {alias for alias in aliases if alias}

    matches: list[str] = []
    for row in rows:
        if not row or not row[0]:
            continue
        bank_name = normalize_space(row[0])
        aliases = bank_aliases(bank_name)
        if any(query_contains_phrase(cleaned_query, alias) for alias in aliases):
            matches.append(bank_name)

    matches.sort(key=lambda value: (-len(value), value.lower()))
    return matches[:MAX_HYBRID_MATCHES]


def understand_query(
    connection: Any,
    settings: dict[str, str],
    metadata: dict[str, Any],
    query: str,
) -> dict[str, Any]:
    cleaned_query = clean_query(query)
    bank_names = detect_bank_mentions(connection, settings, metadata, cleaned_query)
    loan_types = detect_loan_types(cleaned_query)
    intent_type = detect_response_intent(cleaned_query)
    include_policy_fields = should_include_policy_fields(cleaned_query, intent_type)
    user_cibil_score = extract_cibil_score(cleaned_query)
    requested_amount = extract_requested_amount(cleaned_query)
    preferences = detect_offer_preferences(cleaned_query)

    return {
        "cleaned_query": cleaned_query,
        "bank_name": bank_names[0] if bank_names else None,
        "bank_names": bank_names,
        "loan_type": loan_types[0] if loan_types else None,
        "loan_types": loan_types,
        "intent": intent_type,
        "include_policy_fields": include_policy_fields,
        "apply_interest_sort": should_apply_interest_sort(cleaned_query),
        "user_cibil_score": user_cibil_score,
        "requested_amount": requested_amount,
        "preferences": preferences,
    }


def select_text_column_expr(sql_module: Any, column_name: str | None, alias: str) -> Any:
    if column_name:
        return sql_module.SQL("{}::text AS {}").format(
            sql_module.Identifier(column_name),
            sql_module.Identifier(alias),
        )
    return sql_module.SQL("NULL::text AS {}").format(sql_module.Identifier(alias))


def select_numeric_column_expr(sql_module: Any, column_name: str | None, alias: str) -> Any:
    if column_name:
        return sql_module.SQL("{} AS {}").format(
            sql_module.Identifier(column_name),
            sql_module.Identifier(alias),
        )
    return sql_module.SQL("NULL::numeric AS {}").format(sql_module.Identifier(alias))


def build_document_expression(sql_module: Any, searchable_columns: list[str]) -> Any:
    document_parts = [
        sql_module.SQL("COALESCE({col}::text, '')").format(
            col=sql_module.Identifier(column)
        )
        for column in searchable_columns
    ]
    return sql_module.SQL("concat_ws(' ', {})").format(
        sql_module.SQL(", ").join(document_parts)
    )


def build_interest_rate_min_expression(sql_module: Any, metadata: dict[str, Any]) -> Any:
    interest_rate_min_column = metadata.get("interest_rate_min_column")
    if interest_rate_min_column:
        return sql_module.SQL("{}").format(sql_module.Identifier(interest_rate_min_column))

    interest_rate_column = metadata.get("interest_rate_column")
    if interest_rate_column:
        return sql_module.SQL(
            "NULLIF(SUBSTRING({}::text FROM '([0-9]+(?:\\.[0-9]+)?)'), '')::double precision"
        ).format(sql_module.Identifier(interest_rate_column))

    return sql_module.SQL("NULL::double precision")


def build_interest_rate_text_expression(sql_module: Any, metadata: dict[str, Any]) -> Any:
    interest_rate_column = metadata.get("interest_rate_column")
    if interest_rate_column:
        return sql_module.SQL("NULLIF({}::text, '')").format(
            sql_module.Identifier(interest_rate_column)
        )

    min_column = metadata.get("interest_rate_min_column")
    max_column = metadata.get("interest_rate_max_column")
    if min_column and max_column:
        return sql_module.SQL(
            """
            CASE
                WHEN {min_col} IS NOT NULL AND {max_col} IS NOT NULL
                    THEN {min_col}::text || '%% - ' || {max_col}::text || '%%'
                WHEN {min_col} IS NOT NULL
                    THEN {min_col}::text || '%%'
                WHEN {max_col} IS NOT NULL
                    THEN {max_col}::text || '%%'
                ELSE NULL
            END
            """
        ).format(
            min_col=sql_module.Identifier(min_column),
            max_col=sql_module.Identifier(max_column),
        )
    if min_column:
        return sql_module.SQL(
            "CASE WHEN {min_col} IS NOT NULL THEN {min_col}::text || '%%' ELSE NULL END"
        ).format(min_col=sql_module.Identifier(min_column))
    if max_column:
        return sql_module.SQL(
            "CASE WHEN {max_col} IS NOT NULL THEN {max_col}::text || '%%' ELSE NULL END"
        ).format(max_col=sql_module.Identifier(max_column))

    return sql_module.SQL("NULL::text")


def format_scalar(value: Any) -> str | None:
    if value is None:
        return None
    text = normalize_space(str(value))
    return text or None


def compose_offer_description(
    description: Any,
    *,
    min_amount: Any = None,
    max_amount: Any = None,
    processing_fee: Any = None,
    min_tenure: Any = None,
    max_tenure: Any = None,
    min_cibil_score: Any = None,
    repayment_policy: Any = None,
    preclosure_charges: Any = None,
    terms_conditions: Any = None,
    contact_person: Any = None,
    contact_phone: Any = None,
    contact_email: Any = None,
) -> str:
    parts: list[str] = []

    primary_description = format_scalar(description)
    if primary_description:
        parts.append(primary_description)

    min_amount_text = format_scalar(min_amount)
    max_amount_text = format_scalar(max_amount)
    if min_amount_text and max_amount_text:
        parts.append(f"Loan Amount: {min_amount_text} - {max_amount_text}")
    elif min_amount_text:
        parts.append(f"Minimum Loan Amount: {min_amount_text}")
    elif max_amount_text:
        parts.append(f"Maximum Loan Amount: {max_amount_text}")

    min_tenure_text = format_scalar(min_tenure)
    max_tenure_text = format_scalar(max_tenure)
    if min_tenure_text and max_tenure_text:
        parts.append(f"Tenure: {min_tenure_text} - {max_tenure_text} months")
    elif min_tenure_text:
        parts.append(f"Minimum Tenure: {min_tenure_text} months")
    elif max_tenure_text:
        parts.append(f"Maximum Tenure: {max_tenure_text} months")

    min_cibil_text = format_scalar(min_cibil_score)
    if min_cibil_text:
        parts.append(f"Minimum CIBIL Score: {min_cibil_text}")

    processing_fee_text = format_scalar(processing_fee)
    if processing_fee_text:
        parts.append(f"Processing Fee: {processing_fee_text}")

    repayment_policy_text = format_scalar(repayment_policy)
    if repayment_policy_text:
        parts.append(f"Repayment Policy: {repayment_policy_text}")

    preclosure_charges_text = format_scalar(preclosure_charges)
    if preclosure_charges_text:
        parts.append(f"Preclosure Charges: {preclosure_charges_text}")

    terms_conditions_text = format_scalar(terms_conditions)
    if terms_conditions_text and terms_conditions_text != primary_description:
        parts.append(f"Terms & Conditions: {terms_conditions_text}")

    contact_bits = [
        format_scalar(contact_person),
        format_scalar(contact_phone),
        format_scalar(contact_email),
    ]
    contact_bits = [item for item in contact_bits if item]
    if contact_bits:
        parts.append("Contact: " + ", ".join(contact_bits))

    if not parts:
        return "Not available"
    return " | ".join(parts)


def build_record(
    bank_name: Any,
    loan_type: Any,
    description: Any,
    status: Any = "",
    source_text: Any = "",
    rank: Any = 0.0,
    interest_rate: Any = None,
    interest_rate_min: Any = None,
    repayment_policy: Any = None,
    preclosure_charges: Any = None,
    terms_conditions: Any = None,
) -> dict[str, Any]:
    normalized_interest_rate = normalize_space(str(interest_rate or "Not available"))
    parsed_interest_rate_min = coerce_interest_rate_min(interest_rate_min)
    if parsed_interest_rate_min is None:
        parsed_interest_rate_min = extract_min_interest(interest_rate)

    return {
        "bank_name": normalize_space(str(bank_name or "Not available")),
        "loan_type": normalize_space(str(loan_type or "Not available")),
        "description": normalize_space(str(description or source_text or "Not available")),
        "interest_rate": normalized_interest_rate,
        "interest_rate_min": parsed_interest_rate_min,
        "repayment_policy": normalize_space(str(repayment_policy or "")),
        "preclosure_charges": normalize_space(str(preclosure_charges or "")),
        "terms_conditions": normalize_space(str(terms_conditions or "")),
        "status": normalize_space(str(status or "")),
        "source_text": normalize_space(str(source_text or "")),
        "rank": float(rank) if rank is not None else 0.0,
    }


def rows_to_records(rows: list[tuple[Any, ...]]) -> list[dict[str, Any]]:
    return [build_record(*row) for row in rows]


def execute_record_query(
    connection: Any,
    settings: dict[str, str],
    metadata: dict[str, Any],
    rank_expr: Any,
    rank_params: list[Any],
    where_expr: Any,
    where_params: list[Any],
    limit: int,
) -> list[dict[str, Any]]:
    from psycopg import sql

    document_expr = build_document_expression(sql, metadata["searchable_columns"])
    fields = sql.SQL(", ").join(
        [
            select_text_column_expr(sql, metadata["bank_column"], "bank_name"),
            select_text_column_expr(sql, metadata["loan_type_column"], "loan_type"),
            select_text_column_expr(sql, metadata["description_column"], "description"),
            select_text_column_expr(sql, metadata["status_column"], "status"),
            sql.SQL("LEFT({document}, 1200) AS source_text").format(
                document=document_expr
            ),
            sql.SQL("{rank_expr} AS rank").format(rank_expr=rank_expr),
        ]
    )
    query_sql = sql.SQL(
        """
        SELECT {fields}
        FROM {schema}.{table}
        WHERE {where_expr}
        ORDER BY rank DESC, bank_name ASC, loan_type ASC
        LIMIT %s
        """
    ).format(
        fields=fields,
        schema=sql.Identifier(settings["schema"]),
        table=sql.Identifier(settings["table"]),
        where_expr=where_expr,
    )

    with connection.cursor() as cursor:
        cursor.execute(query_sql, tuple(rank_params + where_params + [limit]))
        rows = cursor.fetchall()

    return rows_to_records(rows)


def build_structured_conditions(
    metadata: dict[str, Any],
    intent: dict[str, Any],
    bank_mentions: list[str],
) -> tuple[Any, list[Any], Any, list[Any]] | None:
    from psycopg import sql

    conditions: list[Any] = []
    where_params: list[Any] = []
    score_parts: list[Any] = []
    score_params: list[Any] = []

    if metadata["loan_type_column"] and intent["loan_types"]:
        loan_patterns: list[str] = []
        for loan_type in intent["loan_types"]:
            loan_patterns.extend(LOAN_TYPE_PATTERNS.get(loan_type, (loan_type.lower(),)))
        loan_patterns = list(dict.fromkeys(loan_patterns))
        loan_identifier = sql.Identifier(metadata["loan_type_column"])
        loan_conditions = [
            sql.SQL("{} ILIKE %s").format(loan_identifier)
            for _ in loan_patterns
        ]
        conditions.append(
            sql.SQL("(") + sql.SQL(" OR ").join(loan_conditions) + sql.SQL(")")
        )
        where_params.extend(f"%{pattern}%" for pattern in loan_patterns)
        score_parts.extend(
            sql.SQL("CASE WHEN {} ILIKE %s THEN 3 ELSE 0 END").format(loan_identifier)
            for _ in loan_patterns
        )
        score_params.extend(f"%{pattern}%" for pattern in loan_patterns)

    if metadata["bank_column"] and bank_mentions:
        bank_identifier = sql.Identifier(metadata["bank_column"])
        bank_conditions = [
            sql.SQL("{} ILIKE %s").format(bank_identifier)
            for _ in bank_mentions
        ]
        conditions.append(
            sql.SQL("(") + sql.SQL(" OR ").join(bank_conditions) + sql.SQL(")")
        )
        where_params.extend(f"%{bank}%" for bank in bank_mentions)
        score_parts.extend(
            sql.SQL("CASE WHEN {} ILIKE %s THEN 2 ELSE 0 END").format(bank_identifier)
            for _ in bank_mentions
        )
        score_params.extend(f"%{bank}%" for bank in bank_mentions)

    if not conditions:
        return None

    where_expr = sql.SQL(" AND ").join(conditions)
    if score_parts:
        rank_expr = sql.SQL("(") + sql.SQL(" + ").join(score_parts) + sql.SQL(")")
    else:
        rank_expr = sql.SQL("1")
    return rank_expr, score_params, where_expr, where_params


def search_structured_records(
    connection: Any,
    settings: dict[str, str],
    metadata: dict[str, Any],
    intent: dict[str, Any],
    bank_mentions: list[str],
    limit: int,
) -> list[dict[str, Any]]:
    if not intent["loan_types"] and not bank_mentions:
        return []

    structured = build_structured_conditions(metadata, intent, bank_mentions)
    if structured is None:
        return []

    rank_expr, rank_params, where_expr, where_params = structured
    return execute_record_query(
        connection,
        settings,
        metadata,
        rank_expr,
        rank_params,
        where_expr,
        where_params,
        limit,
    )


def search_full_text_records(
    connection: Any,
    settings: dict[str, str],
    metadata: dict[str, Any],
    cleaned_query: str,
    limit: int,
) -> list[dict[str, Any]]:
    from psycopg import sql

    if not cleaned_query:
        return []

    document_expr = build_document_expression(sql, metadata["searchable_columns"])
    rank_expr = sql.SQL(
        "ts_rank_cd(to_tsvector('simple', {document}), websearch_to_tsquery('simple', %s))"
    ).format(document=document_expr)
    where_expr = sql.SQL(
        "to_tsvector('simple', {document}) @@ websearch_to_tsquery('simple', %s)"
    ).format(document=document_expr)
    return execute_record_query(
        connection,
        settings,
        metadata,
        rank_expr,
        [cleaned_query],
        where_expr,
        [cleaned_query],
        limit,
    )


def search_like_records(
    connection: Any,
    settings: dict[str, str],
    metadata: dict[str, Any],
    cleaned_query: str,
    limit: int,
) -> list[dict[str, Any]]:
    from psycopg import sql

    terms = [term for term in cleaned_query.split() if len(term) > 1]
    if not terms:
        return []

    document_expr = build_document_expression(sql, metadata["searchable_columns"])
    like_values = [f"%{term}%" for term in terms]
    score_expr = sql.SQL("(") + sql.SQL(" + ").join(
        sql.SQL("CASE WHEN {document} ILIKE %s THEN 1 ELSE 0 END").format(
            document=document_expr
        )
        for _ in like_values
    ) + sql.SQL(")")
    where_expr = sql.SQL("(") + sql.SQL(" OR ").join(
        sql.SQL("{document} ILIKE %s").format(document=document_expr)
        for _ in like_values
    ) + sql.SQL(")")
    return execute_record_query(
        connection,
        settings,
        metadata,
        score_expr,
        like_values,
        where_expr,
        like_values,
        limit,
    )


def init_embedding_model() -> Any | None:
    global embedding_model, EMBEDDING_MODEL_INITIALIZED, EMBEDDING_MODEL_LOAD_ERROR

    if EMBEDDING_MODEL_INITIALIZED:
        return embedding_model

    EMBEDDING_MODEL_INITIALIZED = True
    EMBEDDING_MODEL_LOAD_ERROR = None

    if not getenv_bool("ENABLE_EMBEDDINGS", False):
        LOGGER.info("Embedding model initialization skipped because ENABLE_EMBEDDINGS is disabled.")
        return None

    model_name = os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip() or DEFAULT_EMBEDDING_MODEL
    try:
        from sentence_transformers import SentenceTransformer

        local_only = configure_embedding_runtime()
        embedding_model = SentenceTransformer(model_name, local_files_only=local_only)
        LOGGER.info("Embedding model loaded successfully: %s", model_name)
    except Exception as exc:
        embedding_model = None
        EMBEDDING_MODEL_LOAD_ERROR = str(exc).strip() or type(exc).__name__
        LOGGER.exception(
            "Failed to initialize embedding model '%s'. Embedding requests will fail until restart.",
            model_name,
        )

    return embedding_model


def get_query_embedding(query: str) -> list[float]:
    if embedding_model is None:
        detail = EMBEDDING_MODEL_LOAD_ERROR or (
            "Run startup with ENABLE_EMBEDDINGS=true and verify sentence-transformers "
            "and the configured model are available."
        )
        raise RuntimeError(f"Embedding model is not initialized. {detail}")

    vector = embedding_model.encode(clean_query(query), normalize_embeddings=True)
    return vector.tolist()


def fetch_exact_match(
    connection: Any,
    settings: dict[str, str],
    metadata: dict[str, Any],
    intent: str | None,
    apply_interest_sort: bool = False,
    limit: int = MAX_HYBRID_MATCHES,
) -> list[dict[str, Any]]:
    if not intent or not metadata["loan_type_column"]:
        return []

    try:
        from psycopg import sql
    except ImportError:
        return []

    effective_limit = max(1, min(limit, MAX_HYBRID_MATCHES))
    bank_expr = select_text_column_expr(sql, metadata["bank_column"], "bank_name")
    loan_expr = select_text_column_expr(sql, metadata["loan_type_column"], "loan_type")
    description_expr = select_text_column_expr(
        sql,
        metadata["description_column"],
        "description",
    )
    interest_rate_expr = sql.SQL("{} AS interest_rate").format(
        build_interest_rate_text_expression(sql, metadata)
    )
    interest_rate_min_expr = build_interest_rate_min_expression(sql, metadata)
    min_amount_expr = select_numeric_column_expr(sql, metadata["min_amount_column"], "min_amount")
    max_amount_expr = select_numeric_column_expr(sql, metadata["max_amount_column"], "max_amount")
    processing_fee_expr = select_text_column_expr(
        sql, metadata["processing_fee_column"], "processing_fee"
    )
    min_tenure_expr = select_numeric_column_expr(sql, metadata["min_tenure_column"], "min_tenure")
    max_tenure_expr = select_numeric_column_expr(sql, metadata["max_tenure_column"], "max_tenure")
    min_cibil_expr = select_numeric_column_expr(
        sql, metadata["min_cibil_score_column"], "min_cibil_score"
    )
    repayment_policy_expr = select_text_column_expr(
        sql, metadata["repayment_policy_column"], "repayment_policy"
    )
    preclosure_expr = select_text_column_expr(
        sql, metadata["preclosure_charges_column"], "preclosure_charges"
    )
    terms_expr = select_text_column_expr(
        sql, metadata["terms_conditions_column"], "terms_conditions"
    )
    contact_person_expr = select_text_column_expr(
        sql, metadata["contact_person_column"], "contact_person"
    )
    contact_phone_expr = select_text_column_expr(
        sql, metadata["contact_phone_column"], "contact_phone"
    )
    contact_email_expr = select_text_column_expr(
        sql, metadata["contact_email_column"], "contact_email"
    )
    order_by = sql.SQL("bank_name ASC, loan_type ASC")
    outer_where = sql.SQL("TRUE")
    if apply_interest_sort:
        order_by = sql.SQL("interest_rate_min ASC, bank_name ASC, loan_type ASC")
        outer_where = sql.SQL("interest_rate_min IS NOT NULL")

    query_sql = sql.SQL(
        """
        SELECT
            bank_name,
            loan_type,
            description,
            min_amount,
            max_amount,
            processing_fee,
            min_tenure,
            max_tenure,
            min_cibil_score,
            repayment_policy,
            preclosure_charges,
            terms_conditions,
            contact_person,
            contact_phone,
            contact_email,
            interest_rate,
            interest_rate_min
        FROM (
            SELECT
                {bank_expr},
                {loan_expr},
                {description_expr},
                {min_amount_expr},
                {max_amount_expr},
                {processing_fee_expr},
                {min_tenure_expr},
                {max_tenure_expr},
                {min_cibil_expr},
                {repayment_policy_expr},
                {preclosure_expr},
                {terms_expr},
                {contact_person_expr},
                {contact_phone_expr},
                {contact_email_expr},
                {interest_rate_expr},
                {interest_rate_min_expr} AS interest_rate_min
            FROM {schema}.{table}
            WHERE LOWER({loan_type_column}::text) = %s
        ) AS matched_rows
        WHERE {outer_where}
        ORDER BY {order_by}
        LIMIT %s
        """
    ).format(
        bank_expr=bank_expr,
        loan_expr=loan_expr,
        description_expr=description_expr,
        min_amount_expr=min_amount_expr,
        max_amount_expr=max_amount_expr,
        processing_fee_expr=processing_fee_expr,
        min_tenure_expr=min_tenure_expr,
        max_tenure_expr=max_tenure_expr,
        min_cibil_expr=min_cibil_expr,
        repayment_policy_expr=repayment_policy_expr,
        preclosure_expr=preclosure_expr,
        terms_expr=terms_expr,
        contact_person_expr=contact_person_expr,
        contact_phone_expr=contact_phone_expr,
        contact_email_expr=contact_email_expr,
        interest_rate_expr=interest_rate_expr,
        interest_rate_min_expr=interest_rate_min_expr,
        schema=sql.Identifier(settings["schema"]),
        table=sql.Identifier(settings["table"]),
        loan_type_column=sql.Identifier(metadata["loan_type_column"]),
        outer_where=outer_where,
        order_by=order_by,
    )

    with connection.cursor() as cursor:
        cursor.execute(query_sql, (clean_query(intent), effective_limit))
        rows = cursor.fetchall()

    candidate_records: list[dict[str, Any]] = []
    filtered_records: list[dict[str, Any]] = []
    for (
        bank_name,
        loan_type,
        description,
        min_amount,
        max_amount,
        processing_fee,
        min_tenure,
        max_tenure,
        min_cibil_score,
        repayment_policy,
        preclosure_charges,
        terms_conditions,
        contact_person,
        contact_phone,
        contact_email,
        interest_rate,
        interest_rate_min,
    ) in rows:
        summary = compose_offer_description(
            description,
            min_amount=min_amount,
            max_amount=max_amount,
            processing_fee=processing_fee,
            min_tenure=min_tenure,
            max_tenure=max_tenure,
            min_cibil_score=min_cibil_score,
            repayment_policy=repayment_policy,
            preclosure_charges=preclosure_charges,
            terms_conditions=terms_conditions,
            contact_person=contact_person,
            contact_phone=contact_phone,
            contact_email=contact_email,
        )
        record = build_record(
            bank_name=bank_name,
            loan_type=loan_type,
            description=summary,
            source_text=summary,
            rank=1.0,
            interest_rate=interest_rate,
            interest_rate_min=interest_rate_min,
        )
        record["similarity"] = 1.0
        records.append(record)
    return records


def fetch_embedding_match(
    connection: Any,
    settings: dict[str, str],
    metadata: dict[str, Any],
    query_embedding: list[float],
    limit: int = MAX_HYBRID_MATCHES,
) -> list[dict[str, Any]]:
    if not query_embedding or not metadata["embedding_column"]:
        return []

    try:
        from psycopg import sql
    except ImportError:
        return []

    effective_limit = max(1, min(limit, MAX_HYBRID_MATCHES))
    vector_literal = "[" + ",".join(f"{value:.10f}" for value in query_embedding) + "]"
    bank_expr = select_text_column_expr(sql, metadata["bank_column"], "bank_name")
    loan_expr = select_text_column_expr(sql, metadata["loan_type_column"], "loan_type")
    description_expr = select_text_column_expr(
        sql,
        metadata["description_column"],
        "description",
    )
    interest_rate_expr = sql.SQL("{} AS interest_rate").format(
        build_interest_rate_text_expression(sql, metadata)
    )
    interest_rate_min_expr = build_interest_rate_min_expression(sql, metadata)
    min_amount_expr = select_numeric_column_expr(sql, metadata["min_amount_column"], "min_amount")
    max_amount_expr = select_numeric_column_expr(sql, metadata["max_amount_column"], "max_amount")
    processing_fee_expr = select_text_column_expr(
        sql, metadata["processing_fee_column"], "processing_fee"
    )
    min_tenure_expr = select_numeric_column_expr(sql, metadata["min_tenure_column"], "min_tenure")
    max_tenure_expr = select_numeric_column_expr(sql, metadata["max_tenure_column"], "max_tenure")
    min_cibil_expr = select_numeric_column_expr(
        sql, metadata["min_cibil_score_column"], "min_cibil_score"
    )
    repayment_policy_expr = select_text_column_expr(
        sql, metadata["repayment_policy_column"], "repayment_policy"
    )
    preclosure_expr = select_text_column_expr(
        sql, metadata["preclosure_charges_column"], "preclosure_charges"
    )
    terms_expr = select_text_column_expr(
        sql, metadata["terms_conditions_column"], "terms_conditions"
    )
    contact_person_expr = select_text_column_expr(
        sql, metadata["contact_person_column"], "contact_person"
    )
    contact_phone_expr = select_text_column_expr(
        sql, metadata["contact_phone_column"], "contact_phone"
    )
    contact_email_expr = select_text_column_expr(
        sql, metadata["contact_email_column"], "contact_email"
    )

    query_sql = sql.SQL(
        """
        SELECT
            {bank_expr},
            {loan_expr},
            {description_expr},
            {min_amount_expr},
            {max_amount_expr},
            {processing_fee_expr},
            {min_tenure_expr},
            {max_tenure_expr},
            {min_cibil_expr},
            {repayment_policy_expr},
            {preclosure_expr},
            {terms_expr},
            {contact_person_expr},
            {contact_phone_expr},
            {contact_email_expr},
            {interest_rate_expr},
            {interest_rate_min_expr} AS interest_rate_min,
            ({embedding_column} <=> %s::vector) AS distance
        FROM {schema}.{table}
        WHERE {embedding_column} IS NOT NULL
        ORDER BY distance ASC
        LIMIT %s
        """
    ).format(
        bank_expr=bank_expr,
        loan_expr=loan_expr,
        description_expr=description_expr,
        min_amount_expr=min_amount_expr,
        max_amount_expr=max_amount_expr,
        processing_fee_expr=processing_fee_expr,
        min_tenure_expr=min_tenure_expr,
        max_tenure_expr=max_tenure_expr,
        min_cibil_expr=min_cibil_expr,
        repayment_policy_expr=repayment_policy_expr,
        preclosure_expr=preclosure_expr,
        terms_expr=terms_expr,
        contact_person_expr=contact_person_expr,
        contact_phone_expr=contact_phone_expr,
        contact_email_expr=contact_email_expr,
        interest_rate_expr=interest_rate_expr,
        interest_rate_min_expr=interest_rate_min_expr,
        schema=sql.Identifier(settings["schema"]),
        table=sql.Identifier(settings["table"]),
        embedding_column=sql.Identifier(metadata["embedding_column"]),
    )

    with connection.cursor() as cursor:
        cursor.execute(query_sql, (vector_literal, effective_limit))
        rows = cursor.fetchall()

    records: list[dict[str, Any]] = []
    for (
        bank_name,
        loan_type,
        description,
        min_amount,
        max_amount,
        processing_fee,
        min_tenure,
        max_tenure,
        min_cibil_score,
        repayment_policy,
        preclosure_charges,
        terms_conditions,
        contact_person,
        contact_phone,
        contact_email,
        interest_rate,
        interest_rate_min,
        distance,
    ) in rows:
        if distance is None:
            continue

        similarity = max(0.0, 1.0 - float(distance))
        summary = compose_offer_description(
            description,
            min_amount=min_amount,
            max_amount=max_amount,
            processing_fee=processing_fee,
            min_tenure=min_tenure,
            max_tenure=max_tenure,
            min_cibil_score=min_cibil_score,
            repayment_policy=repayment_policy,
            preclosure_charges=preclosure_charges,
            terms_conditions=terms_conditions,
            contact_person=contact_person,
            contact_phone=contact_phone,
            contact_email=contact_email,
        )
        record = build_record(
            bank_name=bank_name,
            loan_type=loan_type,
            description=summary,
            source_text=summary,
            rank=similarity,
            interest_rate=interest_rate,
            interest_rate_min=interest_rate_min,
        )
        record["similarity"] = similarity
        candidate_records.append(record)
        if similarity >= MIN_EMBEDDING_SIMILARITY:
            filtered_records.append(record)

    if filtered_records:
        return filtered_records
    return candidate_records


def search_embedding_records(
    connection: Any,
    settings: dict[str, str],
    metadata: dict[str, Any],
    cleaned_query: str,
    limit: int,
) -> tuple[list[dict[str, Any]], str | None]:
    if not getenv_bool("ENABLE_EMBEDDINGS", False):
        return [], None
    if not cleaned_query or not metadata["embedding_column"]:
        return [], None

    try:
        if embedding_model is None:
            detail = EMBEDDING_MODEL_LOAD_ERROR or (
                "Run startup with ENABLE_EMBEDDINGS=true and verify sentence-transformers "
                "and the configured model are available."
            )
            raise RuntimeError(f"Embedding model is not initialized. {detail}")
        vector = embedding_model.encode(cleaned_query, normalize_embeddings=True).tolist()
    except RuntimeError as exc:
        return [], str(exc)
    except Exception as exc:
        return [], f"Embedding creation failed: {exc}"

    try:
        from psycopg import sql

        document_expr = build_document_expression(sql, metadata["searchable_columns"])
        embedding_identifier = sql.Identifier(metadata["embedding_column"])
        vector_literal = "[" + ",".join(f"{value:.10f}" for value in vector) + "]"
        fields = sql.SQL(", ").join(
            [
                select_text_column_expr(sql, metadata["bank_column"], "bank_name"),
                select_text_column_expr(sql, metadata["loan_type_column"], "loan_type"),
                select_text_column_expr(sql, metadata["description_column"], "description"),
                select_text_column_expr(sql, metadata["status_column"], "status"),
                sql.SQL("LEFT({document}, 1200) AS source_text").format(
                    document=document_expr
                ),
                sql.SQL("(1 - ({embedding} <=> %s::vector)) AS rank").format(
                    embedding=embedding_identifier
                ),
            ]
        )
        query_sql = sql.SQL(
            """
            SELECT {fields}
            FROM {schema}.{table}
            WHERE {embedding} IS NOT NULL
            ORDER BY {embedding} <=> %s::vector ASC
            LIMIT %s
            """
        ).format(
            fields=fields,
            schema=sql.Identifier(settings["schema"]),
            table=sql.Identifier(settings["table"]),
            embedding=embedding_identifier,
        )

        with connection.cursor() as cursor:
            cursor.execute(query_sql, (vector_literal, vector_literal, limit))
            rows = cursor.fetchall()
        return rows_to_records(rows), None
    except Exception as exc:
        return [], f"Embedding search failed: {exc}"


def matches_phrase(haystack: str, needle: str) -> bool:
    return normalize_text(needle) in normalize_text(haystack)


def record_matches_loan_type(record: dict[str, Any], loan_types: list[str]) -> bool:
    haystacks = [
        str(record.get("loan_type") or ""),
        str(record.get("description") or ""),
        str(record.get("source_text") or ""),
    ]
    for loan_type in loan_types:
        phrases = LOAN_TYPE_PATTERNS.get(loan_type, (loan_type.lower(),))
        if any(
            matches_phrase(haystack, phrase)
            for haystack in haystacks
            for phrase in phrases
        ):
            return True
    return False


def record_matches_bank(record: dict[str, Any], bank_mentions: list[str]) -> bool:
    bank_text = str(record.get("bank_name") or "")
    source_text = str(record.get("source_text") or "")
    return any(
        matches_phrase(bank_text, bank) or matches_phrase(source_text, bank)
        for bank in bank_mentions
    )


def dedupe_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str, str, str, str, str, str]] = set()
    unique: list[dict[str, Any]] = []
    for record in records:
        key = (
            normalize_text(str(record.get("bank_name") or "")),
            normalize_text(str(record.get("loan_type") or "")),
            normalize_text(str(record.get("interest_rate", ""))),
            normalize_text(str(record.get("description") or "")),
            normalize_text(str(record.get("repayment_policy", ""))),
            normalize_text(str(record.get("preclosure_charges", ""))),
            normalize_text(str(record.get("terms_conditions", ""))),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(record)
    return unique


def loan_type_matches_intent(value: str, intent: str) -> bool:
    normalized_value = clean_query(value)
    normalized_intent = clean_query(intent)
    if normalized_value == normalized_intent:
        return True
    return detect_intent(value) == intent


def filter_results(
    results: list[dict[str, Any]],
    intent: str | None,
    apply_interest_sort: bool = False,
    limit: int = MAX_HYBRID_MATCHES,
) -> list[dict[str, Any]]:
    filtered: list[dict[str, Any]] = []
    for record in dedupe_records(results):
        loan_type = str(record.get("loan_type") or "")
        if intent and not loan_type_matches_intent(loan_type, intent):
            continue
        if apply_interest_sort and record.get("interest_rate_min") is None:
            continue
        filtered.append(record)

    if apply_interest_sort:
        filtered.sort(
            key=lambda record: (
                float(record.get("interest_rate_min") or 0.0),
                normalize_text(str(record.get("bank_name") or "")),
                normalize_text(str(record.get("loan_type") or "")),
            )
        )
    else:
        filtered.sort(
            key=lambda record: (
                -float(record.get("similarity", record.get("rank", 0.0))),
                normalize_text(str(record.get("bank_name") or "")),
                normalize_text(str(record.get("loan_type") or "")),
            )
        )
    return filtered[: max(1, min(limit, MAX_HYBRID_MATCHES))]


def filter_records_by_intent(
    records: list[dict[str, Any]],
    intent: dict[str, Any],
    bank_mentions: list[str],
) -> list[dict[str, Any]]:
    filtered: list[dict[str, Any]] = []
    for record in records:
        if intent["loan_types"] and not record_matches_loan_type(record, intent["loan_types"]):
            continue
        if bank_mentions and not record_matches_bank(record, bank_mentions):
            continue
        filtered.append(record)
    return dedupe_records(filtered)


def format_db_record(record: dict[str, Any]) -> str:
    cleaned = sanitize_record_for_llm(record)
    return (
        f"Bank: {cleaned['bank_name']}\n"
        f"Loan: {cleaned['loan_type']}\n"
        f"Interest: {cleaned['interest_rate']}"
    )


def build_greeting_response() -> str:
    return GREETING_RESPONSE


def build_policy_context(record: dict[str, Any]) -> str | None:
    policy_parts: list[str] = []

    repayment_policy = format_scalar(record.get("repayment_policy"))
    if repayment_policy:
        policy_parts.append(f"Repayment policy: {repayment_policy}")

    preclosure_charges = format_scalar(record.get("preclosure_charges"))
    if preclosure_charges:
        policy_parts.append(f"Preclosure charges: {preclosure_charges}")

    terms_conditions = format_scalar(record.get("terms_conditions"))
    if terms_conditions:
        policy_parts.append(f"Terms: {terms_conditions}")

    if not policy_parts:
        return None
    return "Policies: " + " ".join(policy_parts)


def format_context_records(
    records: list[dict[str, Any]],
    intent_type: str | None = None,
    include_policy_fields: bool | None = None,
) -> str:
    if not records:
        return NO_DB_FALLBACK_RESPONSE

    resolved_intent = intent_type or str(records[0].get("llm_intent") or "basic")
    should_add_policy = include_policy_fields
    if should_add_policy is None:
        should_add_policy = bool(records[0].get("llm_include_policy")) or resolved_intent == "policy"
    context_blocks: list[str] = []
    for record in dedupe_records(records)[:MAX_HYBRID_MATCHES]:
        compact_line = format_compact_record_line(record)
        if should_add_policy:
            policy_line = build_policy_context(record)
            if policy_line:
                context_blocks.append(f"{compact_line}\n{policy_line}")
                continue
        context_blocks.append(compact_line)

    if not context_blocks:
        return NO_DB_FALLBACK_RESPONSE
    return "\n\n".join(context_blocks)


def is_disapproved_record(record: dict[str, Any]) -> bool:
    status_text = normalize_text(str(record.get("status") or ""))
    description_text = normalize_text(str(record.get("description") or ""))
    return any(
        marker in status_text or marker in description_text
        for marker in DISAPPROVED_MARKERS
    )


def safe_sql_as_string(connection: Any, query_sql: Any) -> str:
    try:
        return query_sql.as_string(connection)
    except Exception:
        return str(query_sql)


def build_hybrid_filters(
    metadata: dict[str, Any],
    query_understanding: dict[str, Any],
) -> tuple[list[Any], list[Any], list[str]]:
    from psycopg import sql

    conditions: list[Any] = []
    params: list[Any] = []
    filters_applied: list[str] = []

    bank_names = query_understanding["bank_names"]
    if metadata["bank_column"] and bank_names:
        bank_identifier = sql.Identifier(metadata["bank_column"])
        bank_conditions = [
            sql.SQL("{} ILIKE %s").format(bank_identifier)
            for _ in bank_names
        ]
        conditions.append(
            sql.SQL("(") + sql.SQL(" OR ").join(bank_conditions) + sql.SQL(")")
        )
        params.extend(f"%{bank_name}%" for bank_name in bank_names)
        filters_applied.append("bank_name")

    loan_types = query_understanding["loan_types"]
    if metadata["loan_type_column"] and loan_types:
        loan_patterns: list[str] = []
        for loan_type in loan_types:
            loan_patterns.extend(LOAN_TYPE_PATTERNS.get(loan_type, (loan_type.lower(),)))
        loan_patterns = list(dict.fromkeys(loan_patterns))
        loan_identifier = sql.Identifier(metadata["loan_type_column"])
        loan_conditions = [
            sql.SQL("{} ILIKE %s").format(loan_identifier)
            for _ in loan_patterns
        ]
        conditions.append(
            sql.SQL("(") + sql.SQL(" OR ").join(loan_conditions) + sql.SQL(")")
        )
        params.extend(f"%{pattern}%" for pattern in loan_patterns)
        filters_applied.append("loan_type")

    requested_amount = query_understanding.get("requested_amount")
    if requested_amount is not None and (
        metadata["min_amount_column"] or metadata["max_amount_column"]
    ):
        amount_parts: list[Any] = []
        if metadata["min_amount_column"]:
            min_amount_identifier = sql.Identifier(metadata["min_amount_column"])
            amount_parts.append(
                sql.SQL("({column} IS NULL OR {column} <= %s)").format(
                    column=min_amount_identifier
                )
            )
            params.append(requested_amount)
        if metadata["max_amount_column"]:
            max_amount_identifier = sql.Identifier(metadata["max_amount_column"])
            amount_parts.append(
                sql.SQL("({column} IS NULL OR {column} >= %s)").format(
                    column=max_amount_identifier
                )
            )
            params.append(requested_amount)
        if amount_parts:
            conditions.append(sql.SQL("(") + sql.SQL(" AND ").join(amount_parts) + sql.SQL(")"))
            filters_applied.append("amount_range")

    return conditions, params, filters_applied


def retrieve_hybrid_records(
    connection: Any,
    settings: dict[str, str],
    metadata: dict[str, Any],
    query_understanding: dict[str, Any],
    limit: int,
) -> tuple[list[dict[str, Any]], dict[str, Any], str | None]:
    from psycopg import sql

    effective_limit = clamp_result_limit(limit)
    debug = {
        "vector_used": "NO",
        "query_embedding_generated": "NO",
        "sql_query_used": "",
        "filters_applied": [],
        "retrieval_type": "HYBRID",
    }

    if not metadata["embedding_column"]:
        return [], debug, (
            f"Missing embedding column for {settings['schema']}.{settings['table']}."
        )

    try:
        query_embedding = get_query_embedding(query_understanding["cleaned_query"])
    except ImportError:
        return [], debug, (
            "Hybrid retrieval requires sentence-transformers for query embeddings."
        )
    except Exception as exc:
        return [], debug, f"Query embedding generation failed: {exc}"

    debug["query_embedding_generated"] = "YES"
    debug["vector_used"] = "YES"
    print("=== RETRIEVAL DEBUG ===")
    print(f"User CIBIL score: {query_understanding.get('user_cibil_score')}")
    print(f"Loan type: {query_understanding.get('loan_type')}")
    print(f"Query text: {query_understanding.get('cleaned_query')}")

    conditions, params, filters_applied = build_hybrid_filters(metadata, query_understanding)
    debug["filters_applied"] = filters_applied

    user_cibil_score = query_understanding.get("user_cibil_score")
    embedding_identifier = sql.Identifier(metadata["embedding_column"])
    vector_literal = "[" + ",".join(f"{value:.10f}" for value in query_embedding) + "]"
    conditions.insert(0, sql.SQL("{embedding} IS NOT NULL").format(embedding=embedding_identifier))

    where_expr = sql.SQL(" AND ").join(conditions) if conditions else sql.SQL("TRUE")
    interest_rate_expr = sql.SQL("{} AS interest_rate").format(
        build_interest_rate_text_expression(sql, metadata)
    )
    interest_rate_min_expr = build_interest_rate_min_expression(sql, metadata)
    bank_expr = select_text_column_expr(sql, metadata["bank_column"], "bank_name")
    loan_expr = select_text_column_expr(sql, metadata["loan_type_column"], "loan_type")
    description_expr = select_text_column_expr(sql, metadata["description_column"], "description")
    min_amount_expr = select_numeric_column_expr(sql, metadata["min_amount_column"], "min_amount")
    max_amount_expr = select_numeric_column_expr(sql, metadata["max_amount_column"], "max_amount")
    min_cibil_expr = select_numeric_column_expr(
        sql, metadata["min_cibil_score_column"], "min_cibil_score"
    )
    repayment_policy_expr = select_text_column_expr(
        sql, metadata["repayment_policy_column"], "repayment_policy"
    )
    preclosure_expr = select_text_column_expr(
        sql, metadata["preclosure_charges_column"], "preclosure_charges"
    )
    terms_expr = select_text_column_expr(
        sql, metadata["terms_conditions_column"], "terms_conditions"
    )

    cibil_rank_expr = sql.SQL("NULL::double precision")
    ranking_params: list[Any] = []
    order_by_parts: list[Any] = []
    if metadata["min_cibil_score_column"] and user_cibil_score not in (None, 0):
        min_cibil_identifier = sql.Identifier(metadata["min_cibil_score_column"])
        cibil_rank_expr = sql.SQL("ABS({column} - %s)").format(
            column=min_cibil_identifier
        )
        ranking_params.append(user_cibil_score)
        order_by_parts.append(sql.SQL("cibil_score_distance ASC NULLS LAST"))

    order_by_parts.append(sql.SQL("distance ASC"))
    if query_understanding["apply_interest_sort"]:
        order_by_parts.append(sql.SQL("interest_rate_min ASC NULLS LAST"))
    order_by_parts.extend((sql.SQL("bank_name ASC"), sql.SQL("loan_type ASC")))
    order_by = sql.SQL(", ").join(order_by_parts)

    query_sql = sql.SQL(
        """
        SELECT
            {bank_expr},
            {loan_expr},
            {description_expr},
            {min_amount_expr},
            {max_amount_expr},
            {min_cibil_expr},
            {repayment_policy_expr},
            {preclosure_expr},
            {terms_expr},
            {interest_rate_expr},
            {interest_rate_min_expr} AS interest_rate_min,
            {cibil_rank_expr} AS cibil_score_distance,
            ({embedding_column} <=> %s::vector) AS distance
        FROM {schema}.{table}
        WHERE {where_expr}
        ORDER BY {order_by}
        LIMIT %s
        """
    ).format(
        bank_expr=bank_expr,
        loan_expr=loan_expr,
        description_expr=description_expr,
        min_amount_expr=min_amount_expr,
        max_amount_expr=max_amount_expr,
        min_cibil_expr=min_cibil_expr,
        repayment_policy_expr=repayment_policy_expr,
        preclosure_expr=preclosure_expr,
        terms_expr=terms_expr,
        interest_rate_expr=interest_rate_expr,
        interest_rate_min_expr=interest_rate_min_expr,
        cibil_rank_expr=cibil_rank_expr,
        embedding_column=embedding_identifier,
        schema=sql.Identifier(settings["schema"]),
        table=sql.Identifier(settings["table"]),
        where_expr=where_expr,
        order_by=order_by,
    )
    debug["sql_query_used"] = safe_sql_as_string(connection, query_sql)
    filter_parameters = {
        "bank": query_understanding.get("bank_names") or [],
        "loan_type": query_understanding.get("loan_types") or [],
        "cibil": query_understanding.get("user_cibil_score"),
        "amount": query_understanding.get("requested_amount"),
    }
    print("=== SQL FILTERS BUILT ===")
    print(f"Filter params: {filter_parameters}")
    print(f"Full SQL query: {debug['sql_query_used']}")

    with connection.cursor() as cursor:
        cursor.execute(
            query_sql,
            tuple(ranking_params + [vector_literal] + params + [effective_limit]),
        )
        rows = cursor.fetchall()

    raw_row_count = len(rows)
    print("=== RAW SQL RESULTS ===")
    print(f"Rows returned before similarity filter: {raw_row_count}")
    candidate_records: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    for (
        bank_name,
        loan_type,
        description,
        min_amount,
        max_amount,
        min_cibil_score,
        repayment_policy,
        preclosure_charges,
        terms_conditions,
        interest_rate,
        interest_rate_min,
        cibil_score_distance,
        distance,
    ) in rows:
        similarity = None if distance is None else max(0.0, 1.0 - float(distance))
        print(
            f"Bank: {bank_name}, CIBIL_col: {min_cibil_score}, similarity: {similarity}"
        )
        if distance is None:
            continue

        summary = compose_offer_description(
            description,
            min_amount=min_amount,
            max_amount=max_amount,
            min_cibil_score=min_cibil_score,
            repayment_policy=repayment_policy,
            preclosure_charges=preclosure_charges,
            terms_conditions=terms_conditions,
        )
        record = build_record(
            bank_name=bank_name,
            loan_type=loan_type,
            description=summary,
            source_text=summary,
            rank=similarity,
            interest_rate=interest_rate,
            interest_rate_min=interest_rate_min,
            repayment_policy=repayment_policy,
            preclosure_charges=preclosure_charges,
            terms_conditions=terms_conditions,
        )
        record["similarity"] = similarity
        record["cibil_score_distance"] = (
            None if cibil_score_distance is None else float(cibil_score_distance)
        )
        record["strategy"] = "hybrid"
        candidate_records.append(record)
        if similarity >= MIN_EMBEDDING_SIMILARITY:
            records.append(record)

    post_similarity_count = len(records)
    final_candidates_count = len(candidate_records)
    if records:
        final_records = dedupe_records(records)[:effective_limit]
    else:
        final_records = dedupe_records(candidate_records)[:effective_limit]
        if final_records:
            print(
                "DEBUG: Similarity threshold removed all rows; using SQL candidates "
                "for debugging."
            )
    print("=== FINAL RESULTS ===")
    print(
        f"Rows remaining after similarity filter (threshold {MIN_EMBEDDING_SIMILARITY}): "
        f"{post_similarity_count}"
    )
    print(f"Rows available after SQL candidate fallback: {final_candidates_count}")

    return final_records, debug, None


def search_db_context(query: str, limit: int = DEFAULT_DB_LIMIT) -> dict[str, Any]:
    cleaned_query = clean_query(query)
    effective_limit = clamp_result_limit(limit)
    default_intent = {
        "cleaned_query": cleaned_query,
        "bank_name": None,
        "bank_names": [],
        "loan_type": None,
        "loan_types": [],
        "intent": detect_response_intent(cleaned_query),
        "include_policy_fields": should_include_policy_fields(
            cleaned_query,
            detect_response_intent(cleaned_query),
        ),
        "apply_interest_sort": should_apply_interest_sort(cleaned_query),
        "user_cibil_score": extract_cibil_score(cleaned_query),
        "requested_amount": extract_requested_amount(cleaned_query),
        "preferences": detect_offer_preferences(cleaned_query),
    }
    default_debug = {
        "vector_used": "NO",
        "query_embedding_generated": "NO",
        "sql_query_used": "",
        "filters_applied": [],
        "retrieval_type": "NONE",
    }
    if not db_enabled():
        return {
            "items": [],
            "error": None,
            "intent": default_intent,
            "bank_mentions": [],
            "strategy": "none",
            "context": NO_DB_FALLBACK_RESPONSE,
            "debug": default_debug,
        }

    settings = get_db_settings()
    try:
        pool = get_db_connection_pool()
    except ImportError:
        return {
            "items": [],
            "error": "Database search requires psycopg and psycopg_pool. Install requirements again.",
            "intent": default_intent,
            "bank_mentions": [],
            "strategy": "none",
            "context": NO_DB_FALLBACK_RESPONSE,
            "debug": default_debug,
        }
    except RuntimeError as exc:
        return {
            "items": [],
            "error": str(exc),
            "intent": default_intent,
            "bank_mentions": [],
            "strategy": "none",
            "context": NO_DB_FALLBACK_RESPONSE,
            "debug": default_debug,
        }

    try:
        with pool.connection() as connection:
            metadata = get_table_metadata(connection, settings["schema"], settings["table"])
            if not metadata["bank_column"] or not metadata["loan_type_column"]:
                return {
                    "items": [],
                    "error": (
                        f"Missing required bank_name or loan_type column in "
                        f"{settings['schema']}.{settings['table']}."
                    ),
                    "intent": default_intent,
                    "bank_mentions": [],
                    "strategy": "none",
                    "context": NO_DB_FALLBACK_RESPONSE,
                    "debug": default_debug,
                }
            if not metadata["embedding_column"]:
                return {
                    "items": [],
                    "error": (
                        f"Missing required embedding column in "
                        f"{settings['schema']}.{settings['table']}."
                    ),
                    "intent": default_intent,
                    "bank_mentions": [],
                    "strategy": "none",
                    "context": NO_DB_FALLBACK_RESPONSE,
                    "debug": default_debug,
                }

            query_understanding = understand_query(
                connection,
                settings,
                metadata,
                cleaned_query,
            )
            records, hybrid_debug, retrieval_error = retrieve_hybrid_records(
                connection,
                settings,
                metadata,
                query_understanding,
                effective_limit,
            )
            print(f"DEBUG: Records after retrieval: {len(records)}")
            if not records:
                print("DEBUG: No records after filtering")
            for record in records:
                record["llm_intent"] = query_understanding["intent"]
                record["llm_include_policy"] = query_understanding["include_policy_fields"]
            strategy = records[0].get("strategy", "hybrid") if records else "hybrid"

        try:
            context = format_context_records(
                records,
                query_understanding["intent"],
                include_policy_fields=query_understanding["include_policy_fields"],
            )
            print("DEBUG: Context built successfully")
        except Exception as exc:
            print(f"ERROR AFTER RETRIEVAL: {exc}")
            import traceback

            traceback.print_exc()
            raise

        return {
            "items": records,
            "error": retrieval_error,
            "intent": query_understanding,
            "bank_mentions": query_understanding["bank_names"],
            "strategy": strategy,
            "context": context,
            "debug": hybrid_debug,
        }
    except Exception as exc:
        print(f"ERROR AFTER RETRIEVAL: {exc}")
        import traceback

        traceback.print_exc()
        return {
            "items": [],
            "error": str(exc),
            "intent": default_intent,
            "bank_mentions": [],
            "strategy": "none",
            "context": NO_DB_FALLBACK_RESPONSE,
            "debug": default_debug,
        }


def build_llm_user_message(
    user_query: str,
    knowledge_items: list[dict[str, Any]] | str,
) -> str:
    if isinstance(knowledge_items, str):
        context_text = knowledge_items.strip() or NO_DB_FALLBACK_RESPONSE
    else:
        context_text = format_context_records(knowledge_items)
    return USER_PROMPT_TEMPLATE.format(
        query=normalize_space(user_query),
        context=context_text,
    )


def strip_code_fences(value: str) -> str:
    text = value.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def parse_llm_selection(response_text: str, record_count: int) -> dict[str, Any] | None:
    try:
        payload = json.loads(strip_code_fences(response_text))
    except json.JSONDecodeError:
        return None

    if not isinstance(payload, dict):
        return None

    raw_indexes = payload.get("selected_record_indexes", [])
    selected_indexes: list[int] = []
    if isinstance(raw_indexes, list):
        for item in raw_indexes:
            if isinstance(item, int) and 1 <= item <= record_count and item not in selected_indexes:
                selected_indexes.append(item)

    using_db_data = str(payload.get("using_db_data", "YES")).strip().upper() == "YES"
    disapproved = bool(payload.get("disapproved", False))
    return {
        "using_db_data": using_db_data,
        "selected_record_indexes": selected_indexes,
        "disapproved": disapproved,
    }


def select_records_from_llm(
    records: list[dict[str, Any]],
    llm_response_text: str | None,
) -> tuple[list[dict[str, Any]], bool, bool]:
    if not records:
        return [], False, False

    parsed = parse_llm_selection(llm_response_text or "", len(records))
    if parsed and parsed["selected_record_indexes"]:
        selected = [records[index - 1] for index in parsed["selected_record_indexes"]]
    else:
        selected = records

    selected = dedupe_records(selected)
    has_disapproved = any(is_disapproved_record(record) for record in selected)
    return selected, True, has_disapproved


def render_database_reply(records: list[dict[str, Any]], disapproved: bool) -> str:
    if not records:
        return NO_DB_FALLBACK_RESPONSE

    if disapproved:
        alternatives = [record for record in records if not is_disapproved_record(record)]
        if alternatives:
            return (
                "The requested loan appears disapproved in the database. "
                "Please consider these available alternatives:\n\n"
                + "\n\n".join(format_db_record(record) for record in alternatives)
            )
        return (
            "The requested loan appears disapproved in the database.\n\n"
            + "\n\n".join(format_db_record(record) for record in records)
        )

    return "\n\n".join(format_db_record(record) for record in records)


def build_response_from_records(
    db_context: dict[str, Any],
    llm_response_text: str | None = None,
    rag_debug: bool = False,
) -> dict[str, Any]:
    records = db_context.get("items", [])
    context_text = db_context.get("context") or format_context_records(records)
    if not records:
        reply = NO_DB_FALLBACK_RESPONSE
        using_db_data = False
    else:
        selected_records, using_db_data, disapproved = select_records_from_llm(
            records, llm_response_text
        )
        if disapproved:
            approved_records = [record for record in records if not is_disapproved_record(record)]
            if approved_records:
                selected_records = dedupe_records(selected_records + approved_records)
        reply = render_database_reply(selected_records, disapproved)

    if rag_debug:
        reply = append_debug_reply(
            reply,
            {"context": context_text, "debug": {}},
            using_db_data=using_db_data,
        )

    return {
        "reply": reply,
        "using_db_data": using_db_data,
        "context": context_text,
    }


def format_retrieval_debug(db_context: dict[str, Any], llm_error: str | None = None) -> str:
    debug = db_context.get("debug") or {}
    filters_applied = debug.get("filters_applied") or []
    sql_query = normalize_space(str(debug.get("sql_query_used") or "")) or "N/A"

    lines = [
        f"Vector Used: {debug.get('vector_used', 'NO')}",
        f"Query Embedding Generated: {debug.get('query_embedding_generated', 'NO')}",
        f"SQL Query Used: {sql_query}",
        f"Filters Applied: {', '.join(filters_applied) if filters_applied else 'None'}",
        f"Retrieval Type: {debug.get('retrieval_type', 'NONE')}",
    ]
    if llm_error:
        lines.append(f"LLM Error: {llm_error}")
    return "\n".join(lines)


def append_debug_reply(
    reply: str,
    db_context: dict[str, Any],
    using_db_data: bool,
    llm_error: str | None = None,
) -> str:
    context_text = db_context.get("context") or NO_DB_FALLBACK_RESPONSE
    return (
        "CONTEXT RECEIVED:\n"
        f"{context_text}\n\n"
        f"USING DB DATA: {'YES' if using_db_data else 'NO'}\n\n"
        f"{format_retrieval_debug(db_context, llm_error=llm_error)}\n\n"
        f"{reply}"
    )


@lru_cache(maxsize=1)
def get_llm_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Missing OPENAI_API_KEY. Add it to your .env file before running."
        )
    return OpenAI(api_key=api_key)


def ask_openai_chat_completion(model: str, user_message: str) -> str:
    print(f"OPENAI API CALL MODEL: {model}", flush=True)
    response = get_llm_client().chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )
    choice = response.choices[0] if response.choices else None
    message = choice.message if choice is not None else None
    content = getattr(message, "content", "") or ""
    if not content:
        raise RuntimeError("OpenAI returned an empty response.")
    return content


def parse_env_list(name: str) -> list[str]:
    raw_value = os.getenv(name, "")
    return [item.strip() for item in raw_value.split(",") if item.strip()]


def format_llm_error_for_logs(exc: Exception) -> str:
    parts = [f"{type(exc).__name__}: {exc}"]
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        response = getattr(exc, "response", None)
        status_code = getattr(response, "status_code", None)
    if status_code is not None:
        parts.append(f"status={status_code}")

    body = ""
    response = getattr(exc, "response", None)
    if response is not None:
        try:
            body = normalize_space(getattr(response, "text", ""))
        except Exception:
            body = ""
    if not body:
        try:
            exc_body = getattr(exc, "body", None)
            if exc_body is not None:
                body = normalize_space(json.dumps(exc_body))
        except Exception:
            body = ""
    if body:
        parts.append(f"body={body[:800]}")
    return " | ".join(parts)


def ask_llm(
    api_url: str,
    model: str,
    user_query: str,
    selected_db_records: list[dict[str, Any]] | str,
) -> str:
    user_message = build_llm_user_message(user_query, selected_db_records)
    env_model = os.getenv(
        "OPENAI_LLM_MODEL",
        os.getenv("OPENROUTER_MODEL", ""),
    ).strip()

    print(
        "OPENAI MODEL CONFIG: "
        f"env_OPENAI_LLM_MODEL={env_model or '<unset>'}; "
        f"requested_model={model}; "
        f"api_url_ignored={'yes' if api_url else 'n/a'}",
        flush=True,
    )

    try:
        response_text = ask_openai_chat_completion(model, user_message)
        return strip_code_fences(response_text)
    except Exception as exc:
        raise exc


def transcribe_audio_bytes(
    whisper_model: Any,
    audio_bytes: bytes,
    beam_size: int,
    language: str,
) -> str:
    segments, _ = whisper_model.transcribe(
        io.BytesIO(audio_bytes),
        beam_size=beam_size,
        language=language or None,
        vad_filter=True,
        condition_on_previous_text=False,
        without_timestamps=True,
        temperature=0.0,
    )
    transcript = " ".join(segment.text.strip() for segment in segments).strip()
    return transcript


def build_audio_payload(reply: str) -> tuple[dict[str, Any], int]:
    started_at = time.perf_counter()
    debug = get_tts_settings()
    try:
        audio_bytes = speak(reply)
        return (
            {
                "base64": base64.b64encode(audio_bytes).decode("ascii"),
                "mime_type": DEFAULT_TTS_MIME_TYPE,
                "error": None,
                "debug": debug,
            },
            round((time.perf_counter() - started_at) * 1000),
        )
    except Exception as exc:
        LOGGER.exception("OpenAI TTS generation failed", extra={"tts_debug": debug})
        return (
            {
                "base64": None,
                "mime_type": DEFAULT_TTS_MIME_TYPE,
                "error": str(exc),
                "debug": debug,
            },
            round((time.perf_counter() - started_at) * 1000),
        )


def build_llm_fallback_reply(
    db_context: dict[str, Any],
    llm_error: Exception,
    rag_debug: bool = False,
) -> str:
    records = db_context.get("items", [])
    error_message = str(llm_error).strip() or "Unknown LLM error."
    if not records:
        reply = NO_DB_FALLBACK_RESPONSE
    else:
        db_reply = render_database_reply(records, disapproved=False)
        reply = (
            "The language model is temporarily unavailable, so here is the "
            "database-backed result instead.\n\n"
            f"{db_reply}"
        )

    if rag_debug:
        return append_debug_reply(
            reply,
            db_context,
            using_db_data=bool(records),
            llm_error=error_message,
        )
    return reply


def get_database_unavailable_reply(db_context: dict[str, Any], rag_debug: bool = False) -> str:
    reply = DB_UNAVAILABLE_RESPONSE
    if rag_debug:
        return append_debug_reply(
            reply,
            db_context,
            using_db_data=False,
            llm_error=str(db_context.get("error") or ""),
        )
    return reply


def process_query(app: Flask, transcript: str, transcript_source: str, stt_ms: int) -> Any:
    started_at = time.perf_counter()
    original_query = normalize_space(transcript)
    cleaned_query = clean_query(transcript)

    if not cleaned_query:
        return jsonify({"error": "No query text was provided."}), 400

    query_type = detect_query_type(cleaned_query)
    if query_type == "greeting":
        reply = build_greeting_response()
        audio, tts_ms = build_audio_payload(reply)
        total_ms = round((time.perf_counter() - started_at) * 1000) + stt_ms
        return jsonify(
            {
                "transcript": original_query,
                "normalized_query": cleaned_query,
                "reply": reply,
                "audio": audio,
                "transcript_source": transcript_source,
                "search": {
                    "enabled": app.config["DB_ENABLED"],
                    "table": app.config["DB_TABLE"],
                    "matches": 0,
                    "error": None,
                    "strategy": "greeting",
                    "intent": {"cleaned_query": cleaned_query, "loan_types": []},
                    "bank_mentions": [],
                    "using_db_data": False,
                    "query_type": query_type,
                    "debug": {
                        "vector_used": "NO",
                        "query_embedding_generated": "NO",
                        "sql_query_used": "",
                        "filters_applied": [],
                        "retrieval_type": "NONE",
                    },
                },
                "timings": {
                    "stt_ms": stt_ms,
                    "db_ms": 0,
                    "llm_ms": 0,
                    "tts_ms": tts_ms,
                    "total_ms": total_ms,
                },
            }
        )

    db_started_at = time.perf_counter()
    db_context = search_db_context(cleaned_query, limit=app.config["DB_RESULT_LIMIT"])
    db_ms = round((time.perf_counter() - db_started_at) * 1000)
    llm_ms = 0
    llm_error = None
    if db_context["items"]:
        llm_started_at = time.perf_counter()
        try:
            reply = ask_llm(
                app.config["API_URL"],
                app.config["MODEL_NAME"],
                original_query,
                db_context["items"],
            )
        except Exception as exc:
            llm_error = str(exc)
            detailed_llm_error = format_llm_error_for_logs(exc)
            print(f"LLM ERROR: {detailed_llm_error}")
            LOGGER.warning("LLM request failed: %s", detailed_llm_error)
            reply = build_llm_fallback_reply(
                db_context,
                exc,
                rag_debug=False,
            )
        llm_ms = round((time.perf_counter() - llm_started_at) * 1000)
    elif db_context["error"]:
        reply = get_database_unavailable_reply(
            db_context,
            rag_debug=False,
        )
    else:
        reply = NO_DB_FALLBACK_RESPONSE
    if app.config["RAG_DEBUG"]:
        reply = append_debug_reply(
            reply,
            db_context,
            using_db_data=bool(db_context["items"]),
            llm_error=llm_error,
        )

    print(f"FINAL RESPONSE: {reply}")
    audio, tts_ms = build_audio_payload(reply)
    total_ms = round((time.perf_counter() - started_at) * 1000) + stt_ms
    return jsonify(
        {
            "transcript": original_query,
            "normalized_query": cleaned_query,
            "reply": reply,
            "audio": audio,
            "transcript_source": transcript_source,
            "search": {
                "enabled": app.config["DB_ENABLED"],
                "table": app.config["DB_TABLE"],
                "matches": len(db_context["items"]),
                "error": db_context["error"],
                "llm_error": llm_error,
                "strategy": db_context["strategy"],
                "intent": db_context["intent"],
                "bank_mentions": db_context["bank_mentions"],
                "using_db_data": bool(db_context["items"]),
                "query_type": query_type,
                "debug": db_context.get("debug", {}),
            },
            "timings": {
                "stt_ms": stt_ms,
                "db_ms": db_ms,
                "llm_ms": llm_ms,
                "tts_ms": tts_ms,
                "total_ms": total_ms,
            },
        }
    )


def build_app(args: argparse.Namespace) -> Flask:
    from faster_whisper import WhisperModel

    whisper_model = WhisperModel(
        args.whisper_model,
        device=args.whisper_device,
        compute_type=args.compute_type,
    )

    app = Flask(__name__)
    app.config["MODEL_NAME"] = args.model
    app.config["WHISPER_MODEL"] = args.whisper_model
    app.config["WHISPER_LANGUAGE"] = args.whisper_language
    app.config["WHISPER_BEAM_SIZE"] = args.beam_size
    app.config["API_URL"] = args.api_url
    app.config["WHISPER_INSTANCE"] = whisper_model
    app.config["DB_ENABLED"] = db_enabled()
    app.config["DB_TABLE"] = get_db_settings().get("table", "")
    app.config["DB_RESULT_LIMIT"] = clamp_result_limit(
        os.getenv("DB_RESULT_LIMIT", str(DEFAULT_DB_LIMIT))
    )
    app.config["RAG_DEBUG"] = args.rag_debug

    init_embedding_model()

    if app.config["DB_ENABLED"]:
        initialize_db_connection_pool()

    @app.get("/")
    def index() -> str:
        return render_template(
            "index.html",
            llm_model=app.config["MODEL_NAME"],
            whisper_model=app.config["WHISPER_MODEL"],
            whisper_language=app.config["WHISPER_LANGUAGE"] or "auto",
            beam_size=app.config["WHISPER_BEAM_SIZE"],
            db_enabled=app.config["DB_ENABLED"],
            db_table=app.config["DB_TABLE"] or "not configured",
        )

    @app.post("/api/chat")
    def chat() -> Any:
        audio_file = request.files.get("audio")
        draft_transcript = (request.form.get("draft_transcript") or "").strip()
        if audio_file is None:
            return jsonify({"error": "No audio file received."}), 400

        audio_bytes = audio_file.read()
        if not audio_bytes:
            return jsonify({"error": "The uploaded audio file is empty."}), 400

        transcript_source = "whisper"
        stt_started_at = time.perf_counter()
        if draft_transcript:
            transcript = draft_transcript
            transcript_source = "browser-live"
            stt_ms = 0
        else:
            transcript = transcribe_audio_bytes(
                app.config["WHISPER_INSTANCE"],
                audio_bytes,
                app.config["WHISPER_BEAM_SIZE"],
                app.config["WHISPER_LANGUAGE"],
            )
            stt_ms = round((time.perf_counter() - stt_started_at) * 1000)

        if not transcript:
            return jsonify({"error": "No speech detected. Please try again."}), 400

        return process_query(app, transcript, transcript_source, stt_ms)

    @app.post("/api/text")
    def text_chat() -> Any:
        payload = request.get_json(silent=True) or {}
        query = str(payload.get("query", "")).strip()
        return process_query(app, query, "text", 0)

    return app


def main() -> int:
    load_env_file()
    args = parse_args()
    try:
        init_embedding_model()
        app = build_app(args)

        print(
            "Voice assistant ready. "
            f"Open http://{args.host}:{args.port} in your browser. "
            f"Whisper={args.whisper_model}, language={args.whisper_language or 'auto'}, "
            f"beam={args.beam_size}, model={args.model}, rag_debug={args.rag_debug}"
        )
        app.run(host=args.host, port=args.port, debug=args.debug)
        return 0
    finally:
        close_db_connection_pool()


if __name__ == "__main__":
    raise SystemExit(main())
