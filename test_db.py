from __future__ import annotations

import logging
import os
import sys
import types

import pytest
import requests
from flask import Flask

from prompt import DB_UNAVAILABLE_RESPONSE, NO_DB_FALLBACK_RESPONSE

from app.repositories.db import (
    TABLE_METADATA_CACHE,
    build_db_conninfo,
    close_db_connection_pool,
    find_preferred_column,
    get_db_connection_pool,
    get_duplicate_embedding_rows,
    get_db_settings,
    get_table_metadata,
    initialize_db_connection_pool,
    warn_if_duplicate_embeddings,
)
from app.routes.api import process_query
from app.services.intent import (
    detect_intent,
    detect_query_type,
    extract_cibil_score,
    extract_requested_amount,
    should_apply_interest_sort,
)
from app.services.llm import (
    ask_llm,
    build_greeting_response,
    build_llm_user_message,
    build_response_from_records,
    format_llm_error_for_logs,
    parse_llm_selection,
)
from app.services.retrieval import (
    build_hybrid_filters,
    configure_embedding_runtime,
    extract_min_interest,
    filter_records_by_intent,
    filter_results,
    format_context_records,
    get_query_embedding,
    init_embedding_model,
    retrieve_hybrid_records,
)
from app.utils.text import clean_query


@pytest.fixture(autouse=True)
def stub_tts(monkeypatch) -> None:
    TABLE_METADATA_CACHE.clear()
    close_db_connection_pool()
    monkeypatch.setattr("app.services.retrieval.embedding_model", None)
    monkeypatch.setattr("app.services.retrieval.EMBEDDING_MODEL_INITIALIZED", False)
    monkeypatch.setattr("app.services.retrieval.EMBEDDING_MODEL_LOAD_ERROR", None)
    monkeypatch.setattr(
        "app.routes.api.build_audio_payload",
        lambda reply: (
            {
                "base64": "ZmFrZS1hdWRpbw==",
                "mime_type": "audio/mpeg",
                "error": None,
            },
            12,
        ),
    )
    yield
    TABLE_METADATA_CACHE.clear()
    close_db_connection_pool()


def make_record(
    bank_name: str,
    loan_type: str,
    description: str,
    *,
    status: str = "",
    interest_rate: str = "8.40% - 9.15%",
    interest_rate_min: float | None = 8.40,
) -> dict[str, object]:
    return {
        "bank_name": bank_name,
        "loan_type": loan_type,
        "description": description,
        "interest_rate": interest_rate,
        "interest_rate_min": interest_rate_min,
        "status": status,
        "source_text": f"{bank_name} {loan_type} {interest_rate} {description} {status}".strip(),
        "rank": 1.0,
    }


class FakeCursor:
    def __init__(self, rows: list[tuple[object, ...]]) -> None:
        self._rows = rows
        self.query = None
        self.params = None

    def execute(self, query, params=None) -> None:
        self.query = query
        self.params = params

    def fetchall(self) -> list[tuple[object, ...]]:
        return self._rows

    def __enter__(self) -> "FakeCursor":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


class FakeConnection:
    def __init__(self, rows: list[tuple[object, ...]]) -> None:
        self.cursor_instance = FakeCursor(rows)

    def cursor(self) -> FakeCursor:
        return self.cursor_instance


def test_clean_query_normalizes_case_and_spacing() -> None:
    assert clean_query("  CAR   LOAN   ") == "car loan"


def test_configure_embedding_runtime_sets_timeout_defaults(monkeypatch) -> None:
    monkeypatch.delenv("HF_HUB_ETAG_TIMEOUT", raising=False)
    monkeypatch.delenv("HF_HUB_DOWNLOAD_TIMEOUT", raising=False)
    monkeypatch.setenv("EMBEDDING_DOWNLOAD_TIMEOUT", "75")
    monkeypatch.setenv("EMBEDDING_LOCAL_ONLY", "true")

    local_only = configure_embedding_runtime()

    assert local_only is True
    assert os.environ["HF_HUB_ETAG_TIMEOUT"] == "75"
    assert os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] == "75"


def test_detect_intent_returns_canonical_loan_type() -> None:
    assert detect_intent("Need an auto loan for a used car") == "Car Loan"


def test_detect_query_type_marks_plain_greeting() -> None:
    assert detect_query_type("Hello") == "greeting"


def test_detect_query_type_marks_loan_question_as_loan_query() -> None:
    assert detect_query_type("Hello, I need a car loan") == "loan_query"


def test_extract_min_interest_handles_common_formats() -> None:
    assert extract_min_interest("8.40% - 9.15%") == 8.40
    assert extract_min_interest("9%") == 9.0
    assert extract_min_interest("not available") is None


def test_extract_cibil_score_reads_score_from_query() -> None:
    assert extract_cibil_score("I need a personal loan with cibil 720") == 720
    assert extract_cibil_score("Credit score 680 for a home loan") == 680
    assert extract_cibil_score("Need a car loan soon") is None


def test_extract_requested_amount_supports_indian_units() -> None:
    assert extract_requested_amount("Need a 5 lakh personal loan") == 500000
    assert extract_requested_amount("Looking for INR 250000 home loan support") == 250000
    assert extract_requested_amount("Need a quick loan") is None


def test_should_apply_interest_sort_detects_low_rate_queries() -> None:
    assert should_apply_interest_sort("show lowest interest car loan") is True
    assert should_apply_interest_sort("show car loan policy") is False


def test_find_preferred_column_respects_candidate_priority() -> None:
    columns = [
        {"name": "embedding", "data_type": "USER-DEFINED", "udt_name": "vector"},
        {"name": "embedding_bge_m3", "data_type": "USER-DEFINED", "udt_name": "vector"},
    ]

    selected = find_preferred_column(columns, ("embedding_bge_m3", "embedding"))

    assert selected == "embedding_bge_m3"


def test_get_table_metadata_prefers_embedding_bge_m3_when_env_is_unset(monkeypatch) -> None:
    columns = [
        {"name": "id", "data_type": "integer", "udt_name": "int4"},
        {"name": "bank_name", "data_type": "text", "udt_name": "text"},
        {"name": "loan_type", "data_type": "text", "udt_name": "text"},
        {"name": "embedding", "data_type": "USER-DEFINED", "udt_name": "vector"},
        {"name": "embedding_bge_m3", "data_type": "USER-DEFINED", "udt_name": "vector"},
    ]

    monkeypatch.delenv("EMBEDDING_COLUMN", raising=False)
    monkeypatch.setattr("app.repositories.db.get_table_columns", lambda *args, **kwargs: columns)

    metadata = get_table_metadata(object(), "public", "bank_offers")

    assert metadata["embedding_column"] == "embedding_bge_m3"


def test_get_table_metadata_uses_module_cache(monkeypatch) -> None:
    call_count = 0
    columns = [
        {"name": "bank_name", "data_type": "text", "udt_name": "text"},
        {"name": "loan_type", "data_type": "text", "udt_name": "text"},
        {"name": "embedding_bge_m3", "data_type": "USER-DEFINED", "udt_name": "vector"},
    ]

    def fake_get_table_columns(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return columns

    monkeypatch.setattr("app.repositories.db.get_table_columns", fake_get_table_columns)

    first = get_table_metadata(object(), "public", "bank_offers")
    second = get_table_metadata(object(), "public", "bank_offers")

    assert call_count == 1
    assert second is first


def test_init_embedding_model_loads_model_once(monkeypatch) -> None:
    created_models: list[object] = []

    class FakeSentenceTransformer:
        def __init__(self, model_name: str, local_files_only: bool = False) -> None:
            self.model_name = model_name
            self.local_files_only = local_files_only
            created_models.append(self)

    monkeypatch.setenv("ENABLE_EMBEDDINGS", "true")
    monkeypatch.setenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    monkeypatch.setattr("app.services.retrieval.configure_embedding_runtime", lambda: True)
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        types.SimpleNamespace(SentenceTransformer=FakeSentenceTransformer),
    )

    first = init_embedding_model()
    second = init_embedding_model()

    assert first is second
    assert len(created_models) == 1
    assert created_models[0].model_name == "BAAI/bge-m3"
    assert created_models[0].local_files_only is True


def test_get_query_embedding_raises_clear_error_when_model_is_not_initialized(monkeypatch) -> None:
    monkeypatch.setattr("app.services.retrieval.embedding_model", None)
    monkeypatch.setattr("app.services.retrieval.EMBEDDING_MODEL_LOAD_ERROR", "Model download failed.")

    with pytest.raises(RuntimeError, match="Embedding model is not initialized"):
        get_query_embedding("lowest interest car loan")


def test_initialize_db_connection_pool_returns_singleton(monkeypatch) -> None:
    created_pools: list[object] = []

    class FakePool:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs
            created_pools.append(self)

        def close(self) -> None:
            return None

    monkeypatch.setattr("app.repositories.db.DB_CONNECTION_POOL", None)
    monkeypatch.setattr("app.repositories.db.DB_POOL_CLEANUP_REGISTERED", False)
    monkeypatch.setattr("app.repositories.db.db_enabled", lambda: True)
    monkeypatch.setattr(
        "app.repositories.db.get_db_settings",
        lambda: {
            "dbname": "credit_ai",
            "user": "postgres",
            "password": "secret",
            "host": "localhost",
            "port": "5432",
            "sslmode": "require",
            "schema": "public",
            "table": "bank_offers",
            "embedding_column": "embedding_bge_m3",
        },
    )
    monkeypatch.setattr(
        "app.repositories.db.build_db_conninfo",
        lambda settings: "dbname=credit_ai user=postgres password=secret host=localhost port=5432 sslmode=require",
    )
    monkeypatch.setattr("app.repositories.db.warn_if_duplicate_embeddings", lambda pool, settings: None)
    monkeypatch.setitem(sys.modules, "psycopg_pool", types.SimpleNamespace(ConnectionPool=FakePool))

    first = initialize_db_connection_pool()
    second = get_db_connection_pool()

    assert first is second
    assert len(created_pools) == 1
    assert created_pools[0].kwargs["min_size"] == 2
    assert created_pools[0].kwargs["max_size"] == 10


def test_get_duplicate_embedding_rows_returns_duplicate_groups() -> None:
    rows = [
        ("Bajaj Finance", "Personal Loan", 2),
        ("Tata Capital", "Personal Loan", 2),
    ]
    connection = FakeConnection(rows)

    duplicate_rows = get_duplicate_embedding_rows(
        connection,
        "avinash",
        "bank_offers",
        "embedding_bge_m3",
    )

    assert duplicate_rows == [
        ("Bajaj Finance", "Personal Loan", 2),
        ("Tata Capital", "Personal Loan", 2),
    ]
    assert "COUNT(*) OVER" in connection.cursor_instance.query.as_string(None)


def test_warn_if_duplicate_embeddings_logs_warning(monkeypatch, caplog) -> None:
    class FakePoolConnection:
        def __enter__(self):
            return object()

        def __exit__(self, exc_type, exc, tb) -> bool:
            return False

    class FakePool:
        def connection(self):
            return FakePoolConnection()

    monkeypatch.setattr(
        "app.repositories.db.get_table_metadata",
        lambda connection, schema, table: {"embedding_column": "embedding_bge_m3"},
    )
    monkeypatch.setattr(
        "app.repositories.db.get_duplicate_embedding_rows",
        lambda connection, schema, table, embedding_column: [
            ("Bajaj Finance", "Personal Loan", 2),
            ("Tata Capital", "Personal Loan", 2),
        ],
    )

    with caplog.at_level(logging.WARNING):
        warn_if_duplicate_embeddings(
            FakePool(),
            {"schema": "avinash", "table": "bank_offers"},
        )

    assert "Duplicate embeddings detected for: Bajaj Finance (Personal Loan), Tata Capital (Personal Loan)" in caplog.text


def test_get_db_settings_builds_supabase_database_url(monkeypatch) -> None:
    monkeypatch.setenv("DB_NAME", "postgres")
    monkeypatch.setenv("DB_USER", "postgres")
    monkeypatch.setenv("DB_PASSWORD", "secret")
    monkeypatch.setenv("DB_HOST", "db.tzfokjbbrrtzejybiboa.supabase.co")
    monkeypatch.setenv("DB_PORT", "5432")
    monkeypatch.setenv("DB_SSLMODE", "require")
    monkeypatch.setenv("DB_TABLE", "bank_offers")

    settings = get_db_settings()

    assert settings["database_url"] == (
        "postgresql://postgres:secret@db.tzfokjbbrrtzejybiboa.supabase.co:5432/postgres"
        "?sslmode=require"
    )


def test_build_db_conninfo_prefers_database_url(monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://postgres:secret@example.com:5432/postgres")
    monkeypatch.setenv("DB_SSLMODE", "require")
    monkeypatch.setenv("DB_TABLE", "bank_offers")
    monkeypatch.setenv("DB_PASSWORD", "secret")

    settings = get_db_settings()

    assert build_db_conninfo(settings) == (
        "postgresql://postgres:secret@example.com:5432/postgres?sslmode=require"
    )


def test_build_hybrid_filters_applies_hard_cibil_filter() -> None:
    metadata = {
        "bank_column": None,
        "loan_type_column": None,
        "min_cibil_score_column": "min_cibil_score",
        "min_amount_column": None,
        "max_amount_column": None,
    }
    query_understanding = {
        "bank_names": [],
        "loan_types": [],
        "user_cibil_score": 600,
        "requested_amount": None,
    }

    conditions, params, filters_applied = build_hybrid_filters(metadata, query_understanding)

    assert len(conditions) == 1
    assert params == [600]
    assert filters_applied == ["cibil"]


def test_build_hybrid_filters_skips_cibil_filter_when_score_is_missing() -> None:
    metadata = {
        "bank_column": None,
        "loan_type_column": None,
        "min_cibil_score_column": "min_cibil_score",
        "min_amount_column": None,
        "max_amount_column": None,
    }
    query_understanding = {
        "bank_names": [],
        "loan_types": [],
        "user_cibil_score": None,
        "requested_amount": None,
    }

    conditions, params, filters_applied = build_hybrid_filters(metadata, query_understanding)

    assert conditions == []
    assert params == []
    assert filters_applied == []


def test_retrieve_hybrid_records_ranks_by_cibil_proximity_before_vector(monkeypatch) -> None:
    metadata = {
        "embedding_column": "embedding_bge_m3",
        "bank_column": "bank_name",
        "loan_type_column": "loan_type",
        "description_column": "description",
        "min_amount_column": None,
        "max_amount_column": None,
        "min_cibil_score_column": "min_cibil_score",
        "repayment_policy_column": None,
        "preclosure_charges_column": None,
        "terms_conditions_column": None,
        "interest_rate_column": "interest_rate",
        "interest_rate_min_column": "interest_rate_min",
        "interest_rate_max_column": None,
    }
    query_understanding = {
        "cleaned_query": "cibil 600 low interest loan",
        "loan_type": "Personal Loan",
        "bank_names": [],
        "loan_types": [],
        "user_cibil_score": 600,
        "requested_amount": None,
        "apply_interest_sort": False,
    }
    rows = [
        (
            "SBI",
            "Personal Loan",
            "Low interest personal loan",
            None,
            None,
            580,
            None,
            None,
            None,
            "8.4%",
            8.4,
            20.0,
            0.1,
        )
    ]
    connection = FakeConnection(rows)

    monkeypatch.setattr("app.services.retrieval.get_query_embedding", lambda query: [0.1, 0.2])
    monkeypatch.setattr("app.services.retrieval.safe_sql_as_string", lambda connection, query_sql: query_sql.as_string(None))

    records, debug, error = retrieve_hybrid_records(
        connection,
        {"schema": "public", "table": "bank_offers"},
        metadata,
        query_understanding,
        limit=5,
    )

    assert error is None
    assert [record["bank_name"] for record in records] == ["SBI"]
    assert connection.cursor_instance.params == (
        600,
        "[0.1000000000,0.2000000000]",
        600,
        5,
    )
    assert 'WHERE "embedding_bge_m3" IS NOT NULL' in debug["sql_query_used"]
    assert '"min_cibil_score" <= %s' in debug["sql_query_used"]
    assert 'ABS("min_cibil_score" - %s) AS cibil_score_distance' in debug["sql_query_used"]
    assert "ORDER BY cibil_score_distance ASC NULLS LAST, distance ASC" in debug["sql_query_used"]


def test_retrieve_hybrid_records_keeps_sql_candidates_when_similarity_is_low(monkeypatch) -> None:
    metadata = {
        "embedding_column": "embedding_bge_m3",
        "bank_column": "bank_name",
        "loan_type_column": "loan_type",
        "description_column": "description",
        "min_amount_column": None,
        "max_amount_column": None,
        "min_cibil_score_column": "min_cibil_score",
        "repayment_policy_column": None,
        "preclosure_charges_column": None,
        "terms_conditions_column": None,
        "interest_rate_column": "interest_rate",
        "interest_rate_min_column": "interest_rate_min",
        "interest_rate_max_column": None,
    }
    query_understanding = {
        "cleaned_query": "cibil 600 low interest loan",
        "loan_type": "Personal Loan",
        "bank_names": [],
        "loan_types": [],
        "user_cibil_score": 600,
        "requested_amount": None,
        "apply_interest_sort": False,
    }
    rows = [
        (
            "Yes Bank",
            "Personal Loan",
            "Loan option",
            None,
            None,
            550,
            None,
            None,
            None,
            "10.0%",
            10.0,
            50.0,
            0.9,
        )
    ]
    connection = FakeConnection(rows)

    monkeypatch.setattr("app.services.retrieval.get_query_embedding", lambda query: [0.1, 0.2])
    monkeypatch.setattr("app.services.retrieval.safe_sql_as_string", lambda connection, query_sql: query_sql.as_string(None))

    records, _debug, error = retrieve_hybrid_records(
        connection,
        {"schema": "public", "table": "bank_offers"},
        metadata,
        query_understanding,
        limit=5,
    )

    assert error is None
    assert [record["bank_name"] for record in records] == ["Yes Bank"]
    assert records[0]["similarity"] == pytest.approx(0.1)
    assert records[0]["cibil_score_distance"] == pytest.approx(50.0)


def test_retrieve_hybrid_records_filters_out_banks_above_user_cibil_score(monkeypatch) -> None:
    metadata = {
        "embedding_column": "embedding_bge_m3",
        "bank_column": "bank_name",
        "loan_type_column": "loan_type",
        "description_column": "description",
        "min_amount_column": None,
        "max_amount_column": None,
        "min_cibil_score_column": "min_cibil_score",
        "repayment_policy_column": None,
        "preclosure_charges_column": None,
        "terms_conditions_column": None,
        "interest_rate_column": "interest_rate",
        "interest_rate_min_column": "interest_rate_min",
        "interest_rate_max_column": None,
    }
    query_understanding = {
        "cleaned_query": "personal loan cibil score 600",
        "loan_type": "Personal Loan",
        "bank_names": [],
        "loan_types": [],
        "user_cibil_score": 600,
        "requested_amount": None,
        "apply_interest_sort": False,
    }
    rows = [
        (
            "SBI",
            "Personal Loan",
            "Eligible loan option",
            None,
            None,
            600,
            None,
            None,
            None,
            "9.0%",
            9.0,
            0.0,
            0.2,
        ),
        (
            "ICICI Bank",
            "Personal Loan",
            "Should be filtered by SQL",
            None,
            None,
            700,
            None,
            None,
            None,
            "9.5%",
            9.5,
            100.0,
            0.1,
        ),
        (
            "Kotak",
            "Personal Loan",
            "Should also be filtered by SQL",
            None,
            None,
            700,
            None,
            None,
            None,
            "10.0%",
            10.0,
            100.0,
            0.3,
        ),
    ]

    class FilteringCursor(FakeCursor):
        def fetchall(self) -> list[tuple[object, ...]]:
            query_text = self.query.as_string(None)
            if '"min_cibil_score" <= %s' not in query_text:
                return self._rows
            threshold = self.params[-2]
            return [row for row in self._rows if row[5] is None or row[5] <= threshold]

    class FilteringConnection(FakeConnection):
        def __init__(self, rows: list[tuple[object, ...]]) -> None:
            self.cursor_instance = FilteringCursor(rows)

    connection = FilteringConnection(rows)

    monkeypatch.setattr("app.services.retrieval.get_query_embedding", lambda query: [0.1, 0.2])
    monkeypatch.setattr(
        "app.services.retrieval.safe_sql_as_string",
        lambda connection, query_sql: query_sql.as_string(None),
    )

    records, debug, error = retrieve_hybrid_records(
        connection,
        {"schema": "public", "table": "bank_offers"},
        metadata,
        query_understanding,
        limit=5,
    )

    assert error is None
    assert all(record["min_cibil_score"] <= 600 for record in records)
    assert "ICICI Bank" not in {record["bank_name"] for record in records}
    assert "Kotak" not in {record["bank_name"] for record in records}
    assert '"min_cibil_score" <= %s' in debug["sql_query_used"]


def test_filter_records_by_intent_keeps_only_requested_loan_type() -> None:
    records = [
        make_record("Axis Bank", "Car Loan", "Fast approval for new cars"),
        make_record("Axis Bank", "Home Loan", "Floating-rate housing finance"),
    ]

    filtered = filter_records_by_intent(
        records,
        {"cleaned_query": "car loan", "loan_types": ["Car Loan"]},
        [],
    )

    assert [record["loan_type"] for record in filtered] == ["Car Loan"]


def test_filter_results_keeps_only_requested_loan_type_and_sorts_by_similarity() -> None:
    records = [
        {**make_record("Bank B", "Car Loan", "Used car finance"), "similarity": 0.83},
        {**make_record("Bank A", "Home Loan", "Housing finance"), "similarity": 0.99},
        {**make_record("Bank A", "Car Loan", "New car finance"), "similarity": 0.95},
    ]

    filtered = filter_results(records, "Car Loan")

    assert [record["bank_name"] for record in filtered] == ["Bank A", "Bank B"]
    assert all(record["loan_type"] == "Car Loan" for record in filtered)


def test_filter_results_sorts_by_interest_rate_when_requested() -> None:
    records = [
        make_record("Bank B", "Car Loan", "Used car finance", interest_rate="9.20%", interest_rate_min=9.2),
        make_record("Bank A", "Car Loan", "New car finance", interest_rate="8.40% - 9.15%", interest_rate_min=8.4),
        make_record("Bank C", "Car Loan", "No parsed rate", interest_rate="Not available", interest_rate_min=None),
    ]

    filtered = filter_results(records, "Car Loan", apply_interest_sort=True)

    assert [record["bank_name"] for record in filtered] == ["Bank A", "Bank B"]
    assert all(record["interest_rate_min"] is not None for record in filtered)


def test_parse_llm_selection_accepts_json_code_fence() -> None:
    parsed = parse_llm_selection(
        '```json\n{"using_db_data":"YES","selected_record_indexes":[2],"disapproved":false}\n```',
        3,
    )

    assert parsed == {
        "using_db_data": True,
        "selected_record_indexes": [2],
        "disapproved": False,
    }


def test_build_response_from_records_returns_empty_context_message() -> None:
    payload = build_response_from_records({"items": [], "context": NO_DB_FALLBACK_RESPONSE})

    assert payload["reply"] == NO_DB_FALLBACK_RESPONSE
    assert payload["using_db_data"] is False


def test_build_greeting_response_returns_friendly_message() -> None:
    assert build_greeting_response() == (
        "Hello! How can I assist you with loan information today?"
    )


def test_format_llm_error_for_logs_includes_status_and_body() -> None:
    response = requests.Response()
    response.status_code = 429
    response._content = b'{"error":"rate limited"}'
    exc = requests.HTTPError("429 Client Error: Too Many Requests", response=response)

    formatted = format_llm_error_for_logs(exc)

    assert "HTTPError: 429 Client Error: Too Many Requests" in formatted
    assert "status=429" in formatted
    assert 'body={"error":"rate limited"}' in formatted


def test_format_context_records_uses_only_compact_fields() -> None:
    context = format_context_records(
        [
            make_record(
                "Bank A",
                "Car Loan",
                "Long internal description that should not reach the LLM",
                status="Approved",
            )
        ]
    )

    assert context == "Bank A | Car Loan | 8.40% - 9.15%"
    assert "description" not in context.lower()
    assert "approved" not in context.lower()


def test_format_context_records_handles_sparse_records_safely() -> None:
    context = format_context_records([{"bank_name": "Bank A"}])

    assert context == "Bank A | Not available | Not available"


def test_build_llm_user_message_contains_only_cleaned_records() -> None:
    message = build_llm_user_message(
        "Car loan",
        [
            make_record(
                "Bank A",
                "Car Loan",
                "Internal policy text that must stay out of the prompt",
            )
        ],
    )

    assert "USER_QUERY:\nCar loan" in message
    assert (
        "Only recommend banks where the user's CIBIL score meets or exceeds the "
        "bank's minimum CIBIL requirement."
    ) in message
    assert "CLEANED_RECORDS:\nInstruction:" in message
    assert "Available loan offers from database:\nBank A | Car Loan | 8.40%–9.15%" in message
    assert "policy" not in message.lower()
    assert "description" not in message.lower()


def test_process_query_skips_database_for_greeting(monkeypatch) -> None:
    app = Flask(__name__)
    app.config["DB_ENABLED"] = True
    app.config["DB_TABLE"] = "loan_policies"
    app.config["DB_RESULT_LIMIT"] = 5
    app.config["RAG_DEBUG"] = False

    def fail_search(*args, **kwargs):
        raise AssertionError("search_db_context should not be called for greetings")

    monkeypatch.setattr("app.routes.api.search_db_context", fail_search)

    with app.app_context():
        response = process_query(app, "hello", "text", 0)

    payload = response.get_json()
    assert payload["reply"] == build_greeting_response()
    assert payload["search"]["strategy"] == "greeting"
    assert payload["search"]["query_type"] == "greeting"
    assert payload["search"]["using_db_data"] is False
    assert payload["search"]["debug"]["retrieval_type"] == "NONE"


def test_process_query_formats_db_results_with_llm(monkeypatch) -> None:
    app = Flask(__name__)
    app.config["DB_ENABLED"] = True
    app.config["DB_TABLE"] = "loan_policies"
    app.config["DB_RESULT_LIMIT"] = 5
    app.config["RAG_DEBUG"] = False
    app.config["API_URL"] = "https://example.com"
    app.config["MODEL_NAME"] = "formatter-model"

    records = [make_record("Bank A", "Car Loan", "Car finance up to 80 percent")]

    def fake_search(*args, **kwargs):
        return {
            "items": records,
            "error": None,
            "intent": {"cleaned_query": "car loan", "loan_types": ["Car Loan"]},
            "bank_mentions": [],
            "strategy": "hybrid",
            "context": "[1]\nBank Name: Bank A",
            "debug": {
                "vector_used": "YES",
                "query_embedding_generated": "YES",
                "sql_query_used": "SELECT ... ORDER BY embedding <=> %s::vector ASC LIMIT %s",
                "filters_applied": ["loan_type"],
                "retrieval_type": "HYBRID",
            },
        }

    captured: dict[str, object] = {}

    def fake_ask_llm(api_url, model, user_query, selected_db_records):
        captured["api_url"] = api_url
        captured["model"] = model
        captured["user_query"] = user_query
        captured["selected_db_records"] = selected_db_records
        return "Bank: Bank A\nLoan: Car Loan\nInterest: 8.40% - 9.15%"

    monkeypatch.setattr("app.routes.api.search_db_context", fake_search)
    monkeypatch.setattr("app.routes.api.ask_llm", fake_ask_llm)

    with app.app_context():
        response = process_query(app, "Car loan", "text", 0)

    payload = response.get_json()
    assert payload["reply"] == "Bank: Bank A\nLoan: Car Loan\nInterest: 8.40% - 9.15%"
    assert payload["search"]["using_db_data"] is True
    assert payload["search"]["debug"]["retrieval_type"] == "HYBRID"
    assert captured == {
        "api_url": "https://example.com",
        "model": "formatter-model",
        "user_query": "Car loan",
        "selected_db_records": records,
    }


def test_process_query_returns_fallback_when_db_has_no_records(monkeypatch) -> None:
    app = Flask(__name__)
    app.config["DB_ENABLED"] = True
    app.config["DB_TABLE"] = "loan_policies"
    app.config["DB_RESULT_LIMIT"] = 5
    app.config["RAG_DEBUG"] = False
    app.config["API_URL"] = "https://example.com"
    app.config["MODEL_NAME"] = "formatter-model"

    def fake_search(*args, **kwargs):
        return {
            "items": [],
            "error": None,
            "intent": {"cleaned_query": "car loan", "loan_types": ["Car Loan"]},
            "bank_mentions": [],
            "strategy": "hybrid",
            "context": NO_DB_FALLBACK_RESPONSE,
            "debug": {
                "vector_used": "YES",
                "query_embedding_generated": "YES",
                "sql_query_used": "SELECT ... ORDER BY embedding <=> %s::vector ASC LIMIT %s",
                "filters_applied": ["loan_type"],
                "retrieval_type": "HYBRID",
            },
        }

    def fail_ask_llm(*args, **kwargs):
        raise AssertionError("ask_llm should not be called when no DB records are found")

    monkeypatch.setattr("app.routes.api.search_db_context", fake_search)
    monkeypatch.setattr("app.routes.api.ask_llm", fail_ask_llm)

    with app.app_context():
        response = process_query(app, "Car loan", "text", 0)

    payload = response.get_json()
    assert payload["reply"] == NO_DB_FALLBACK_RESPONSE
    assert payload["search"]["using_db_data"] is False
    assert payload["timings"]["llm_ms"] == 0


def test_process_query_returns_system_issue_when_database_is_unavailable(monkeypatch) -> None:
    app = Flask(__name__)
    app.config["DB_ENABLED"] = True
    app.config["DB_TABLE"] = "loan_policies"
    app.config["DB_RESULT_LIMIT"] = 5
    app.config["RAG_DEBUG"] = False
    app.config["API_URL"] = "https://example.com"
    app.config["MODEL_NAME"] = "formatter-model"

    def fake_search(*args, **kwargs):
        return {
            "items": [],
            "error": "connection failed",
            "intent": {"cleaned_query": "car loan", "loan_types": ["Car Loan"]},
            "bank_mentions": [],
            "strategy": "none",
            "context": NO_DB_FALLBACK_RESPONSE,
            "debug": {
                "vector_used": "NO",
                "query_embedding_generated": "NO",
                "sql_query_used": "",
                "filters_applied": [],
                "retrieval_type": "NONE",
            },
        }

    def fail_ask_llm(*args, **kwargs):
        raise AssertionError("ask_llm should not be called when the database is unavailable")

    monkeypatch.setattr("app.routes.api.search_db_context", fake_search)
    monkeypatch.setattr("app.routes.api.ask_llm", fail_ask_llm)

    with app.app_context():
        response = process_query(app, "Car loan", "text", 0)

    payload = response.get_json()
    assert payload["reply"] == DB_UNAVAILABLE_RESPONSE
    assert payload["search"]["using_db_data"] is False
    assert payload["search"]["error"] == "connection failed"


def test_process_query_returns_db_reply_when_llm_is_rate_limited(monkeypatch) -> None:
    app = Flask(__name__)
    app.config["DB_ENABLED"] = True
    app.config["DB_TABLE"] = "loan_policies"
    app.config["DB_RESULT_LIMIT"] = 5
    app.config["RAG_DEBUG"] = False
    app.config["API_URL"] = "https://example.com"
    app.config["MODEL_NAME"] = "formatter-model"

    records = [make_record("Bank A", "Car Loan", "Car finance up to 80 percent")]

    def fake_search(*args, **kwargs):
        return {
            "items": records,
            "error": None,
            "intent": {"cleaned_query": "car loan", "loan_types": ["Car Loan"]},
            "bank_mentions": [],
            "strategy": "hybrid",
            "context": "[1]\nBank Name: Bank A",
            "debug": {
                "vector_used": "YES",
                "query_embedding_generated": "YES",
                "sql_query_used": "SELECT ... ORDER BY embedding <=> %s::vector ASC LIMIT %s",
                "filters_applied": ["loan_type"],
                "retrieval_type": "HYBRID",
            },
        }

    def fail_ask_llm(*args, **kwargs):
        response = requests.Response()
        response.status_code = 429
        raise requests.HTTPError("429 Client Error: Too Many Requests", response=response)

    monkeypatch.setattr("app.routes.api.search_db_context", fake_search)
    monkeypatch.setattr("app.routes.api.ask_llm", fail_ask_llm)

    with app.app_context():
        response = process_query(app, "Car loan", "text", 0)

    payload = response.get_json()
    assert response.status_code == 200
    assert "temporarily unavailable" in payload["reply"]
    assert "Bank A" in payload["reply"]
    assert "Too Many Requests" not in payload["reply"]
    assert payload["search"]["using_db_data"] is True
    assert payload["search"]["llm_error"] == "429 Client Error: Too Many Requests"
    assert payload["audio"]["error"] is None


def test_ask_llm_uses_openai_chat_completion(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY_LLM", "test-key")
    captured: dict[str, object] = {}

    class FakeChatCompletions:
        def create(self, *, model, messages):
            captured["model"] = model
            captured["messages"] = messages
            return type(
                "FakeResponse",
                (),
                {
                    "choices": [
                        type(
                            "FakeChoice",
                            (),
                            {"message": type("FakeMessage", (), {"content": "Approved response"})()},
                        )()
                    ]
                },
            )()

    fake_client = type(
        "FakeClient",
        (),
        {"chat": type("FakeChat", (), {"completions": FakeChatCompletions()})()},
    )()
    monkeypatch.setattr("app.services.llm.get_llm_client", lambda: fake_client)

    reply = ask_llm(
        "",
        "gpt-5-nano-2025-08-07",
        "Car loan",
        [make_record("Bank A", "Car Loan", "Short description")],
    )

    assert reply == "Approved response"
    assert captured["model"] == "gpt-5-nano-2025-08-07"
    assert len(captured["messages"]) == 2


def test_build_response_from_records_uses_only_selected_db_rows() -> None:
    records = [
        make_record("Bank A", "Car Loan", "Car finance up to 80 percent"),
        make_record("Bank B", "Car Loan", "Used car loan with fixed EMI"),
    ]

    payload = build_response_from_records(
        {"items": records, "context": ""},
        llm_response_text='{"using_db_data":"YES","selected_record_indexes":[2],"disapproved":false}',
    )

    assert "Bank B" in payload["reply"]
    assert "Bank A" not in payload["reply"]
    assert payload["using_db_data"] is True


def test_build_response_from_records_handles_disapproved_with_alternative() -> None:
    records = [
        make_record(
            "Bank A",
            "Car Loan",
            "Application marked disapproved after review",
            status="Disapproved",
        ),
        make_record(
            "Bank B",
            "Car Loan",
            "Alternative offer for salaried customers",
            status="Approved",
        ),
    ]

    payload = build_response_from_records(
        {"items": records, "context": ""},
        llm_response_text='{"using_db_data":"YES","selected_record_indexes":[1],"disapproved":true}',
    )

    assert "disapproved" in payload["reply"].lower()
    assert "Bank B" in payload["reply"]
    assert "Bank A" not in payload["reply"]
