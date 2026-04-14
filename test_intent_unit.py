"""Unit tests for pure intent parsing helpers."""

import pytest

from app.services.intent import (
    detect_loan_types,
    detect_offer_preferences,
    detect_query_type,
    detect_response_intent,
    extract_cibil_score,
    extract_requested_amount,
    should_include_policy_fields,
)
from app.utils.text import clean_query


@pytest.mark.parametrize(
    ("query", "expected_type"),
    [
        ("hello", "greeting"),
        ("hi", "greeting"),
        ("good morning", "greeting"),
        ("sbi home loan", "loan_query"),
        ("low interest personal loan", "loan_query"),
    ],
)
def test_detect_query_type_classifies_greetings_and_loan_queries(query: str, expected_type: str) -> None:
    """Verify detect_query_type classifies standalone greetings and loan-related queries correctly."""
    assert detect_query_type(query) == expected_type


def test_detect_query_type_treats_mixed_greeting_and_loan_request_as_loan_query() -> None:
    """Verify detect_query_type prioritizes loan intent when a greeting and loan request appear together."""
    assert detect_query_type("hi i need a home loan") == "loan_query"


@pytest.mark.parametrize(
    ("query", "expected_score"),
    [
        ("my cibil is 720", 720),
        ("credit score 850", 850),
    ],
)
def test_extract_cibil_score_returns_valid_scores(query: str, expected_score: int) -> None:
    """Verify extract_cibil_score returns the expected integer when a valid score is present."""
    assert extract_cibil_score(query) == expected_score


@pytest.mark.parametrize(
    "query",
    [
        "tell me about home loans",
        "my cibil is 250",
        "credit score 950",
    ],
)
def test_extract_cibil_score_returns_none_for_missing_or_out_of_range_scores(query: str) -> None:
    """Verify extract_cibil_score returns None when no score exists or the score is outside 300 to 900."""
    assert extract_cibil_score(query) is None


@pytest.mark.parametrize(
    ("query", "expected_amount"),
    [
        ("5 lakh", 500000.0),
        ("2 crore", 20000000.0),
        ("10 lac", 1000000.0),
        ("INR 500000", 500000.0),
        ("Rs. 250000", 250000.0),
    ],
)
def test_extract_requested_amount_returns_expected_amounts(query: str, expected_amount: float) -> None:
    """Verify extract_requested_amount parses common Indian unit and currency formats into floats."""
    assert extract_requested_amount(query) == expected_amount


def test_extract_requested_amount_returns_none_when_amount_is_missing() -> None:
    """Verify extract_requested_amount returns None when the query does not include a parsable amount."""
    assert extract_requested_amount("please suggest a loan for me") is None


@pytest.mark.parametrize(
    ("query", "expected_types"),
    [
        ("home loan query", ["Home Loan"]),
        ("personal loan", ["Personal Loan"]),
    ],
)
def test_detect_loan_types_returns_expected_matches(query: str, expected_types: list[str]) -> None:
    """Verify detect_loan_types returns the expected canonical loan type names for recognized phrases."""
    assert detect_loan_types(query) == expected_types


def test_detect_loan_types_returns_empty_list_when_no_type_is_found() -> None:
    """Verify detect_loan_types returns an empty list when no known loan type appears in the query."""
    assert detect_loan_types("hello there") == []


@pytest.mark.parametrize(
    ("query", "expected_intent"),
    [
        ("compare sbi and hdfc", "comparison"),
        ("what is the repayment policy", "policy"),
        ("tell me about loan options", "basic"),
    ],
)
def test_detect_response_intent_returns_expected_intent(query: str, expected_intent: str) -> None:
    """Verify detect_response_intent distinguishes comparison, policy, and generic basic queries."""
    assert detect_response_intent(clean_query(query)) == expected_intent


@pytest.mark.parametrize(
    ("query", "intent_type"),
    [
        ("tell me anything", "policy"),
        ("what are the repayment charges", "basic"),
    ],
)
def test_should_include_policy_fields_returns_true_for_policy_intent_or_keywords(query: str, intent_type: str) -> None:
    """Verify should_include_policy_fields returns True for explicit policy intent or policy-related keywords."""
    assert should_include_policy_fields(clean_query(query), intent_type) is True


@pytest.mark.parametrize(
    ("query", "expected_preferences"),
    [
        ("cheapest loan", ["low_interest"]),
        ("i have low cibil score", ["low_cibil"]),
    ],
)
def test_detect_offer_preferences_returns_expected_preference_flags(
    query: str,
    expected_preferences: list[str],
) -> None:
    """Verify detect_offer_preferences identifies low-interest and low-cibil preference signals."""
    assert detect_offer_preferences(clean_query(query)) == expected_preferences
