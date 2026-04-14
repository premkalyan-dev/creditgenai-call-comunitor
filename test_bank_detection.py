"""Unit tests for bank alias generation and bank mention detection."""

from __future__ import annotations

import ast
import inspect
import re
import textwrap
from typing import Any
from unittest import mock

import pytest

from app.config import BANK_ALIAS_STOPWORDS
from app.services import intent as intent_module
from app.services.intent import detect_bank_mentions
from app.utils.text import clean_query, normalize_space

try:
    import pytest_mock  # noqa: F401
except ImportError:

    @pytest.fixture
    def mocker() -> Any:
        """Provide a small fallback compatible with pytest-mock's mocker fixture."""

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


def _load_nested_bank_aliases():
    """Compile and return the nested bank_aliases() helper from detect_bank_mentions()."""

    source = inspect.getsource(intent_module.detect_bank_mentions)
    outer_function = ast.parse(textwrap.dedent(source)).body[0]
    inner_function = next(
        node
        for node in outer_function.body
        if isinstance(node, ast.FunctionDef) and node.name == "bank_aliases"
    )

    module = ast.Module(body=[inner_function], type_ignores=[])
    ast.fix_missing_locations(module)

    namespace = {
        "BANK_ALIAS_STOPWORDS": BANK_ALIAS_STOPWORDS,
        "clean_query": clean_query,
        "normalize_space": normalize_space,
        "re": re,
    }
    exec(compile(module, filename="<bank_aliases>", mode="exec"), namespace)
    return namespace["bank_aliases"]


BANK_ALIASES = _load_nested_bank_aliases()


@pytest.fixture
def settings() -> dict[str, str]:
    """Return minimal database settings required by detect_bank_mentions()."""

    return {"schema": "public", "table": "loan_products"}


@pytest.fixture
def metadata() -> dict[str, str | None]:
    """Return metadata with a valid bank column configured."""

    return {"bank_column": "bank_name"}


def _build_connection(mocker: Any, rows: list[tuple[str]]) -> Any:
    """Create a mocked DB connection whose cursor returns the provided rows."""

    cursor = mocker.Mock()
    cursor.fetchall.return_value = rows

    cursor_context = mocker.MagicMock()
    cursor_context.__enter__.return_value = cursor
    cursor_context.__exit__.return_value = None

    connection = mocker.Mock()
    connection.cursor.return_value = cursor_context
    return connection


def test_bank_aliases_includes_full_name_alias() -> None:
    """Verify bank_aliases() includes the normalized full-name alias for State Bank of India."""

    aliases = BANK_ALIASES("State Bank of India")
    assert "state bank of india" in aliases


def test_bank_aliases_includes_no_spaces_alias() -> None:
    """Verify bank_aliases() includes the compact alias without spaces for State Bank of India."""

    aliases = BANK_ALIASES("State Bank of India")
    assert "statebankofindia" in aliases


def test_bank_aliases_includes_acronym_alias() -> None:
    """Verify bank_aliases() includes the SBI acronym alias for State Bank of India."""

    aliases = BANK_ALIASES("State Bank of India")
    assert "sbi" in aliases


def test_bank_aliases_includes_without_bank_variant() -> None:
    """Verify bank_aliases() includes a variant with the word bank removed for State Bank of India."""

    aliases = BANK_ALIASES("State Bank of India")
    assert "state of india" in aliases or "state" in aliases


def test_bank_aliases_excludes_empty_strings() -> None:
    """Verify bank_aliases() filters empty strings out of the generated alias set."""

    aliases = BANK_ALIASES("State Bank of India")
    assert "" not in aliases


def test_detect_bank_mentions_returns_sbi_for_sbi_home_loan(
    mocker: Any,
    settings: dict[str, str],
    metadata: dict[str, str | None],
) -> None:
    """Verify detect_bank_mentions() returns SBI for a query that mentions SBI explicitly."""

    rows = [
        ("SBI",),
        ("HDFC Bank",),
        ("ICICI Bank",),
        ("Punjab National Bank",),
        ("Punjab & Sind Bank",),
    ]
    connection = _build_connection(mocker, rows)

    result = detect_bank_mentions(connection, settings, metadata, clean_query("sbi home loan"))

    assert result == ["SBI"]


def test_detect_bank_mentions_prefers_punjab_national_bank_over_punjab_indian_bank(
    mocker: Any,
    settings: dict[str, str],
    metadata: dict[str, str | None],
) -> None:
    """Verify detect_bank_mentions() prefers the longer specific Punjab National Bank match over Punjab Indian Bank."""

    rows = [
        ("Punjab National Bank",),
        ("Punjab Indian Bank",),
    ]
    connection = _build_connection(mocker, rows)

    result = detect_bank_mentions(connection, settings, metadata, clean_query("punjab national bank loan"))

    assert result == ["Punjab National Bank"]


def test_detect_bank_mentions_returns_both_banks_for_ambiguous_punjab_query(
    mocker: Any,
    settings: dict[str, str],
    metadata: dict[str, str | None],
) -> None:
    """Verify detect_bank_mentions() returns both matching Punjab banks for an ambiguous Punjab bank query."""

    rows = [
        ("Punjab National Bank",),
        ("Punjab & Sind Bank",),
    ]
    connection = _build_connection(mocker, rows)

    result = detect_bank_mentions(connection, settings, metadata, clean_query("punjab bank loan"))

    assert result == ["Punjab National Bank", "Punjab & Sind Bank"]


def test_detect_bank_mentions_returns_empty_list_when_query_has_no_bank_mention(
    mocker: Any,
    settings: dict[str, str],
    metadata: dict[str, str | None],
) -> None:
    """Verify detect_bank_mentions() returns an empty list when the query mentions no bank aliases."""

    rows = [
        ("SBI",),
        ("HDFC Bank",),
        ("ICICI Bank",),
        ("Punjab National Bank",),
        ("Punjab & Sind Bank",),
    ]
    connection = _build_connection(mocker, rows)

    result = detect_bank_mentions(connection, settings, metadata, clean_query("home loan interest rates"))

    assert result == []


def test_detect_bank_mentions_returns_empty_list_when_bank_column_is_missing(
    mocker: Any,
    settings: dict[str, str],
) -> None:
    """Verify detect_bank_mentions() returns an empty list immediately when bank_column is not configured."""

    connection = mocker.Mock()

    result = detect_bank_mentions(
        connection,
        settings,
        {"bank_column": None},
        clean_query("sbi home loan"),
    )

    assert result == []
    connection.cursor.assert_not_called()
