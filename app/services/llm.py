from __future__ import annotations

import json
import logging
import os
import re
from functools import lru_cache
from typing import Any

from openai import OpenAI
from prompt import (
    DB_UNAVAILABLE_RESPONSE,
    NO_DB_FALLBACK_RESPONSE,
    SYSTEM_PROMPT,
    USER_PROMPT_TEMPLATE,
)

from app.services.retrieval import (
    dedupe_records,
    format_context_records,
    format_db_record,
    is_disapproved_record,
)
from app.services.usage_tracker import record_error, record_llm_usage
from app.utils.text import normalize_space

LOGGER = logging.getLogger(__name__)


def build_greeting_response() -> str:
    return "Hello! How can I assist you with loan information today?"


def _format_interest_value(value: Any) -> str | None:
    if value in (None, ""):
        return None
    try:
        return f"{float(value):.2f}%"
    except (TypeError, ValueError):
        text = normalize_space(str(value))
        return text or None


def _extract_interest_bounds(record: dict[str, Any]) -> tuple[Any, Any]:
    interest_min = record.get("interest_rate_min")
    interest_max = record.get("interest_rate_max")
    if interest_max not in (None, ""):
        return interest_min, interest_max

    raw_interest = normalize_space(str(record.get("interest_rate") or ""))
    matches = re.findall(r"(\d+(?:\.\d+)?)", raw_interest)
    if interest_min in (None, "") and matches:
        interest_min = matches[0]
    if interest_max in (None, "") and len(matches) >= 2:
        interest_max = matches[1]
    elif interest_max in (None, ""):
        interest_max = interest_min
    return interest_min, interest_max


def _format_interest_range(record: dict[str, Any]) -> str | None:
    interest_min, interest_max = _extract_interest_bounds(record)
    formatted_min = _format_interest_value(interest_min)
    formatted_max = _format_interest_value(interest_max)
    if formatted_min and formatted_max:
        if formatted_min == formatted_max:
            return formatted_min
        return f"{formatted_min}–{formatted_max}"
    if formatted_min:
        return formatted_min
    if formatted_max:
        return formatted_max

    raw_interest = normalize_space(str(record.get("interest_rate") or ""))
    return raw_interest or None


def _format_amount_value(value: Any) -> str | None:
    if value in (None, ""):
        return None
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        text = normalize_space(str(value))
        return text or None

    if numeric_value >= 10_000_000:
        amount = numeric_value / 10_000_000
        suffix = "Cr"
    elif numeric_value >= 100_000:
        amount = numeric_value / 100_000
        suffix = "L"
    elif numeric_value >= 1_000:
        amount = numeric_value / 1_000
        suffix = "K"
    else:
        amount = numeric_value
        suffix = ""

    if float(amount).is_integer():
        amount_text = str(int(amount))
    else:
        amount_text = f"{amount:.2f}".rstrip("0").rstrip(".")
    return f"₹{amount_text}{suffix}"


def _format_compact_offer(record: dict[str, Any], include_policy_fields: bool) -> str:
    line_parts = [
        normalize_space(str(record.get("bank_name") or "Not available")),
        normalize_space(str(record.get("loan_type") or "Not available")),
    ]

    interest_text = _format_interest_range(record)
    if interest_text:
        line_parts.append(interest_text)

    min_cibil_score = record.get("min_cibil_score")
    if min_cibil_score not in (None, ""):
        line_parts.append(f"CIBIL: {normalize_space(str(min_cibil_score))}")

    min_amount = record.get("min_amount")
    max_amount = record.get("max_amount")
    if min_amount is not None and max_amount is not None:
        formatted_min_amount = _format_amount_value(min_amount)
        formatted_max_amount = _format_amount_value(max_amount)
        if formatted_min_amount and formatted_max_amount:
            line_parts.append(f"{formatted_min_amount}–{formatted_max_amount}")

    lines = [" | ".join(line_parts)]
    if include_policy_fields:
        policy_parts: list[str] = []
        repayment_policy = normalize_space(str(record.get("repayment_policy") or ""))
        preclosure_charges = normalize_space(str(record.get("preclosure_charges") or ""))
        if repayment_policy:
            policy_parts.append(f"Repayment: {repayment_policy}")
        if preclosure_charges:
            policy_parts.append(f"Preclosure: {preclosure_charges}")
        if policy_parts:
            lines.append("  " + " | ".join(policy_parts))

    return "\n".join(lines)


def build_llm_user_message(
    user_query: str,
    knowledge_items: list[dict[str, Any]] | str,
) -> str:
    instruction = (
        "Only recommend banks where the user's CIBIL score meets or exceeds the "
        "bank's minimum CIBIL requirement."
    )
    if isinstance(knowledge_items, str):
        context_text = knowledge_items.strip() or NO_DB_FALLBACK_RESPONSE
    else:
        limited_records = knowledge_items[:5]
        include_policy_fields = False
        if limited_records:
            include_policy_fields = bool(limited_records[0].get("llm_include_policy"))

        formatted_records = [
            _format_compact_offer(record, include_policy_fields)
            for record in limited_records
        ]
        context_text = "Available loan offers from database:"
        if formatted_records:
            context_text += "\n" + "\n".join(formatted_records)
        else:
            context_text = NO_DB_FALLBACK_RESPONSE
    return USER_PROMPT_TEMPLATE.format(
        query=normalize_space(user_query),
        context=f"Instruction: {instruction}\n{context_text}",
    )


def strip_code_fences(value: str) -> str:
    text = value.strip()
    if text.startswith("```"):
        import re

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
    api_key = os.getenv("OPENAI_API_KEY_LLM", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY_LLM is not set")
    return OpenAI(api_key=api_key)


def ask_openai_chat_completion(model: str, user_message: str, conversation_history: list[dict[str, str]] | None = None) -> str:
    print(f"OPENAI API CALL MODEL: {model}", flush=True)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if conversation_history:
        messages.extend(conversation_history)
    messages.append({"role": "user", "content": user_message})
    try:
        response = get_llm_client().chat.completions.create(
            model=model,
            messages=messages,
        )
        choice = response.choices[0] if response.choices else None
        message = choice.message if choice is not None else None
        content = getattr(message, "content", "") or ""
        if not content:
            raise RuntimeError("OpenAI returned an empty response.")
        usage = getattr(response, "usage", None)
        record_llm_usage(
            model,
            getattr(usage, "prompt_tokens", 0) or 0,
            getattr(usage, "completion_tokens", 0) or 0,
        )
        return content
    except Exception:
        record_error(f"llm/{model}")
        raise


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


def _normalize_bank_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def _build_bank_aliases(bank_name: str) -> set[str]:
    normalized = _normalize_bank_name(bank_name)
    aliases = {normalized}
    compact = normalized.replace(" ", "")
    if compact:
        aliases.add(compact)

    terms = [term for term in normalized.split() if term]
    if terms:
        aliases.add("".join(term[0] for term in terms))

    without_bank = normalize_space(re.sub(r"\bbank\b", "", normalized)).strip()
    if without_bank:
        aliases.add(without_bank)
        aliases.add(without_bank.replace(" ", ""))

    return {alias for alias in aliases if alias}


def _extract_reply_bank_mentions(reply_text: str) -> set[str]:
    ignored_tokens = {"API", "APR", "CIBIL", "EMI", "GST", "INR", "LLM", "NO", "ROI", "YES"}
    candidates: set[str] = set()

    for match in re.findall(r"\b[A-Z]{2,}\b", reply_text):
        if match not in ignored_tokens:
            candidates.add(match.strip())

    for match in re.findall(
        r"\b(?:[A-Z][A-Za-z&.-]+(?:\s+[A-Z][A-Za-z&.-]+){0,5}\s+(?:Bank|Finance|Financial|Finserv|Capital))\b",
        reply_text,
    ):
        candidates.add(match.strip())

    return {candidate for candidate in candidates if candidate}


def _log_hallucinated_banks(reply_text: str, selected_db_records: list[dict[str, Any]]) -> None:
    if not selected_db_records:
        return

    allowed_aliases: set[str] = set()
    for record in selected_db_records[:5]:
        bank_name = normalize_space(str(record.get("bank_name") or ""))
        if bank_name:
            allowed_aliases.update(_build_bank_aliases(bank_name))

    for bank_name in sorted(_extract_reply_bank_mentions(reply_text)):
        if _build_bank_aliases(bank_name).isdisjoint(allowed_aliases):
            LOGGER.warning("LLM hallucination detected: %s not in context", bank_name)


def ask_llm(
    api_url: str,
    model: str,
    user_query: str,
    selected_db_records: list[dict[str, Any]] | str,
    conversation_history: list[dict[str, str]] | None = None,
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
        response_text = ask_openai_chat_completion(model, user_message, conversation_history=conversation_history)
        cleaned_response = strip_code_fences(response_text)
        if isinstance(selected_db_records, list):
            _log_hallucinated_banks(cleaned_response, selected_db_records)
        return cleaned_response
    except Exception as exc:
        raise exc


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
