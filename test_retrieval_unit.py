"""Unit tests for retrieval helpers in app.services.retrieval."""

from __future__ import annotations

from typing import Any
from unittest import mock

import pytest

from prompt import NO_DB_FALLBACK_RESPONSE

from app.services.retrieval import (
    build_hybrid_filters,
    build_record,
    format_context_records,
    retrieve_hybrid_records,
    search_db_context,
)

try:
    import pytest_mock  # noqa: F401
except ImportError:

    @pytest.fixture
    def mocker() -> Any:
        """Provide a tiny pytest-mock style fallback when the plugin is unavailable locally."""

        patchers: list[mock._patch[Any]] = []

        class SimpleMocker:
            Mock = mock.Mock
            MagicMock = mock.MagicMock
            call = mock.call
            ANY = mock.ANY

            def patch(self, target: str, *args: Any, **kwargs: Any) -> Any:
                patcher = mock.patch(target, *args, **kwargs)
                started = patcher.start()
                patchers.append(patcher)
                return started

        helper = SimpleMocker()
        yield helper

        while patchers:
            patchers.pop().stop()


@pytest.fixture
def metadata() -> dict[str, Any]:
    """Return table metadata matching the columns referenced by retrieval helpers."""

    return {
        "bank_column": "bank_name",
        "loan_type_column": "loan_type",
        "description_column": "description",
        "status_column": "status",
        "searchable_columns": ["bank_name", "loan_type", "description"],
        "embedding_column": "embedding",
        "min_amount_column": None,
        "max_amount_column": None,
        "min_cibil_score_column": None,
        "repayment_policy_column": None,
        "preclosure_charges_column": None,
        "terms_conditions_column": None,
        "interest_rate_column": "interest_rate",
        "interest_rate_min_column": None,
        "interest_rate_max_column": None,
    }


@pytest.fixture
def settings() -> dict[str, str]:
    """Return minimal DB settings used by retrieval SQL builders."""

    return {"schema": "public", "table": "loan_products"}


def _base_understood_query(**overrides: Any) -> dict[str, Any]:
    """Create a retrieval understanding payload with sensible defaults."""

    payload = {
        "cleaned_query": "home loan",
        "bank_names": [],
        "loan_types": [],
        "requested_amount": None,
        "user_cibil_score": None,
        "apply_interest_sort": False,
        "loan_type": None,
        "intent": "basic",
        "include_policy_fields": False,
    }
    payload.update(overrides)
    return payload


def _build_connection(mocker: Any, rows: list[tuple[Any, ...]]) -> Any:
    """Create a connection mock with a cursor context manager that returns rows."""

    cursor = mocker.Mock()
    cursor.fetchall.return_value = rows

    cursor_context = mocker.MagicMock()
    cursor_context.__enter__.return_value = cursor
    cursor_context.__exit__.return_value = None

    connection = mocker.Mock()
    connection.cursor.return_value = cursor_context
    return connection


def test_build_hybrid_filters_returns_bank_filter_for_bank_names(metadata: dict[str, Any]) -> None:
    """Verify build_hybrid_filters adds a bank-name filter when bank_names are present."""

    conditions, params, filters_applied = build_hybrid_filters(
        metadata,
        _base_understood_query(bank_names=["SBI"]),
    )

    assert len(conditions) == 1
    assert "bank_name" in str(conditions[0])
    assert params == ["%SBI%"]
    assert filters_applied == ["bank_name"]


def test_build_hybrid_filters_returns_loan_type_filter_for_loan_types(metadata: dict[str, Any]) -> None:
    """Verify build_hybrid_filters adds loan-type matching patterns when loan_types are present."""

    conditions, params, filters_applied = build_hybrid_filters(
        metadata,
        _base_understood_query(loan_types=["Home Loan"]),
    )

    assert len(conditions) == 1
    assert "loan_type" in str(conditions[0])
    assert "%home loan%" in params
    assert filters_applied == ["loan_type"]


def test_build_hybrid_filters_returns_both_filters_when_bank_and_loan_type_exist(
    metadata: dict[str, Any],
) -> None:
    """Verify build_hybrid_filters returns bank and loan-type filters together when both are supplied."""

    conditions, params, filters_applied = build_hybrid_filters(
        metadata,
        _base_understood_query(bank_names=["SBI"], loan_types=["Home Loan"]),
    )

    assert len(conditions) == 2
    assert "bank_name" in str(conditions[0])
    assert "loan_type" in str(conditions[1])
    assert "%SBI%" in params
    assert "%home loan%" in params
    assert filters_applied == ["bank_name", "loan_type"]


def test_build_hybrid_filters_returns_empty_filters_when_no_bank_or_loan_type(
    metadata: dict[str, Any],
) -> None:
    """Verify build_hybrid_filters returns no conditions, params, or applied filters when nothing is understood."""

    conditions, params, filters_applied = build_hybrid_filters(
        metadata,
        _base_understood_query(),
    )

    assert conditions == []
    assert params == []
    assert filters_applied == []


def test_format_context_records_returns_non_empty_string_for_valid_records() -> None:
    """Verify format_context_records creates a readable LLM context block for valid records."""

    records = [
        {
            "bank_name": "SBI",
            "loan_type": "Home Loan",
            "interest_rate": "8.5%",
        }
    ]

    context = format_context_records(records)

    assert isinstance(context, str)
    assert context
    assert "SBI" in context
    assert "Home Loan" in context


def test_format_context_records_returns_fallback_for_empty_records() -> None:
    """Verify format_context_records returns the shared no-records fallback when the input list is empty."""

    assert format_context_records([]) == NO_DB_FALLBACK_RESPONSE


def test_build_record_maps_values_into_normalized_output_keys() -> None:
    """Verify build_record normalizes the ordered retrieval fields into the output dict consumed downstream."""

    record = build_record(
        bank_name=" SBI ",
        loan_type=" Home Loan ",
        description=" Great offer ",
        status=" active ",
        source_text=" original source ",
        rank="0.75",
        interest_rate="8.5%",
        interest_rate_min=None,
        repayment_policy=" monthly emi ",
        preclosure_charges=" 2% ",
        terms_conditions=" standard terms ",
    )

    assert record["bank_name"] == "SBI"
    assert record["loan_type"] == "Home Loan"
    assert record["description"] == "Great offer"
    assert record["status"] == "active"
    assert record["source_text"] == "original source"
    assert record["interest_rate"] == "8.5%"
    assert record["interest_rate_min"] == 8.5
    assert record["repayment_policy"] == "monthly emi"
    assert record["preclosure_charges"] == "2%"
    assert record["terms_conditions"] == "standard terms"
    assert record["rank"] == 0.75


def test_search_db_context_returns_error_when_pool_is_unavailable(mocker: Any) -> None:
    """Verify search_db_context returns an error payload when acquiring the DB pool raises a runtime error."""

    mocker.patch("app.services.retrieval.db_enabled", return_value=True)
    mocker.patch(
        "app.services.retrieval.get_db_settings",
        return_value={"schema": "public", "table": "loan_products"},
    )
    mocker.patch(
        "app.services.retrieval.get_db_connection_pool",
        side_effect=RuntimeError("Database pool unavailable"),
    )

    result = search_db_context("sbi home loan")

    assert result["error"] == "Database pool unavailable"
    assert result["strategy"] == "none"
    assert result["items"] == []


def test_search_db_context_returns_none_strategy_when_db_is_disabled(mocker: Any) -> None:
    """Verify search_db_context short-circuits to strategy none when database access is disabled."""

    mocker.patch("app.services.retrieval.db_enabled", return_value=False)

    result = search_db_context("sbi home loan")

    assert result["strategy"] == "none"
    assert result["error"] is None
    assert result["items"] == []
    assert result["context"] == NO_DB_FALLBACK_RESPONSE


def test_retrieve_hybrid_records_calls_get_query_embedding_when_enabled(
    mocker: Any,
    settings: dict[str, str],
    metadata: dict[str, Any],
) -> None:
    """Verify retrieve_hybrid_records requests a query embedding before running the hybrid SQL query."""

    mocker.patch("app.services.retrieval.getenv_bool", return_value=True)
    get_query_embedding = mocker.patch(
        "app.services.retrieval.get_query_embedding",
        return_value=[0.1, 0.2, 0.3],
    )
    connection = _build_connection(mocker, rows=[])

    records, debug, error = retrieve_hybrid_records(
        connection,
        settings,
        metadata,
        _base_understood_query(cleaned_query="sbi home loan"),
        limit=5,
    )

    get_query_embedding.assert_called_once_with("sbi home loan")
    assert records == []
    assert error is None
    assert debug["query_embedding_generated"] == "YES"
    assert debug["vector_used"] == "YES"
