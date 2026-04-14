from __future__ import annotations

import re
from typing import Any

from app.config import (
    AMOUNT_UNIT_MULTIPLIERS,
    BANK_ALIAS_STOPWORDS,
    COMPARISON_QUERY_KEYWORDS,
    GREETING_PATTERNS,
    LOAN_QUERY_KEYWORDS,
    LOAN_TYPE_PATTERNS,
    LOW_CIBIL_QUERY_PATTERNS,
    LOW_INTEREST_QUERY_PATTERNS,
    MAX_HYBRID_MATCHES,
    POLICY_QUERY_KEYWORDS,
)
from app.utils.text import clean_query, normalize_space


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
