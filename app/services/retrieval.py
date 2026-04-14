from __future__ import annotations

import logging
import os
import re
from typing import Any

from prompt import NO_DB_FALLBACK_RESPONSE

from app.config import (
    DEFAULT_DB_LIMIT,
    DEFAULT_EMBEDDING_MODEL,
    DISAPPROVED_MARKERS,
    LOAN_TYPE_PATTERNS,
    MAX_HYBRID_MATCHES,
    MIN_EMBEDDING_SIMILARITY,
    getenv_bool,
)
from app.repositories.db import db_enabled, get_db_connection_pool, get_db_settings, get_table_metadata
from app.services.intent import (
    detect_intent,
    detect_offer_preferences,
    detect_response_intent,
    extract_cibil_score,
    extract_requested_amount,
    should_apply_interest_sort,
    should_include_policy_fields,
    understand_query,
)
from app.utils.text import clean_query, normalize_space, normalize_text

LOGGER = logging.getLogger(__name__)
embedding_model: Any | None = None
EMBEDDING_MODEL_INITIALIZED = False
EMBEDDING_MODEL_LOAD_ERROR: str | None = None


def _infer_db_error_hint(error_text: str) -> str | None:
    normalized = normalize_text(error_text)
    if "could not translate host name" in normalized or "getaddrinfo failed" in normalized:
        return "Hint: the DB host could not be resolved. Check DB_HOST, DNS, or whether the Supabase host still exists."
    if "connection refused" in normalized or "actively refused" in normalized:
        return "Hint: PostgreSQL is not accepting connections on that host/port. Check whether the server is running and reachable."
    if "password authentication failed" in normalized or "authentication failed" in normalized:
        return "Hint: the database credentials were rejected. Check DB_USER and DB_PASSWORD."
    if "does not exist" in normalized and "relation" in normalized:
        return "Hint: the configured table is missing. Check DB_SCHEMA and DB_TABLE."
    if "missing required bank_name or loan_type column" in normalized:
        return "Hint: the configured table is present, but the expected bank_name or loan_type columns are missing."
    if "missing required embedding column" in normalized:
        return "Hint: the configured table is present, but the embedding column is missing."
    if "ssl" in normalized:
        return "Hint: SSL negotiation failed. Check DB_SSLMODE and the server's SSL requirements."
    if "database connection pool is not configured" in normalized:
        return "Hint: one or more DB env vars are missing, or DB_TABLE is empty."
    return None


def _log_db_error(stage: str, error: str | Exception, settings: dict[str, Any] | None = None) -> None:
    if isinstance(error, Exception):
        error_text = f"{type(error).__name__}: {error}"
    else:
        error_text = str(error)

    message = f"DB ERROR [{stage}]: {error_text}"
    if settings:
        message += (
            " | "
            f"host={settings.get('host', '<unset>')} "
            f"port={settings.get('port', '<unset>')} "
            f"dbname={settings.get('dbname', '<unset>')} "
            f"schema={settings.get('schema', '<unset>')} "
            f"table={settings.get('table', '<unset>')} "
            f"sslmode={settings.get('sslmode', '<unset>')}"
        )
    hint = _infer_db_error_hint(error_text)
    if hint:
        message += f" | {hint}"
    print(message)
    LOGGER.error(message)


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
    min_cibil_score: Any = None,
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
        "min_cibil_score": min_cibil_score,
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
            min_cibil_score=min_cibil_score,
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
            min_cibil_score=min_cibil_score,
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

    user_cibil_score = query_understanding.get("user_cibil_score")
    if metadata["min_cibil_score_column"] and user_cibil_score is not None:
        min_cibil_identifier = sql.Identifier(metadata["min_cibil_score_column"])
        conditions.append(
            sql.SQL("{column} <= %s").format(
                column=min_cibil_identifier
            )
        )
        params.append(user_cibil_score)
        filters_applied.append("cibil")
        LOGGER.debug("CIBIL filter: score <= %s", user_cibil_score)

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
    if metadata["min_cibil_score_column"] and user_cibil_score is not None:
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
            min_cibil_score=min_cibil_score,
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
        _log_db_error(
            "pool-import",
            "Database search requires psycopg and psycopg_pool. Install requirements again.",
            settings,
        )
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
        _log_db_error("pool-init", exc, settings)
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
                missing_columns_error = (
                    f"Missing required bank_name or loan_type column in "
                    f"{settings['schema']}.{settings['table']}."
                )
                _log_db_error("metadata", missing_columns_error, settings)
                return {
                    "items": [],
                    "error": missing_columns_error,
                    "intent": default_intent,
                    "bank_mentions": [],
                    "strategy": "none",
                    "context": NO_DB_FALLBACK_RESPONSE,
                    "debug": default_debug,
                }
            if not metadata["embedding_column"]:
                missing_embedding_error = (
                    f"Missing required embedding column in "
                    f"{settings['schema']}.{settings['table']}."
                )
                _log_db_error("metadata", missing_embedding_error, settings)
                return {
                    "items": [],
                    "error": missing_embedding_error,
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
            if retrieval_error:
                _log_db_error("retrieval", retrieval_error, settings)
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
            _log_db_error("context-build", exc, settings)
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
        _log_db_error("search-db-context", exc, settings)
        return {
            "items": [],
            "error": str(exc),
            "intent": default_intent,
            "bank_mentions": [],
            "strategy": "none",
            "context": NO_DB_FALLBACK_RESPONSE,
            "debug": default_debug,
        }
