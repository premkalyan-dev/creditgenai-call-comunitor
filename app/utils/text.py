from __future__ import annotations

import re


def normalize_space(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def normalize_text(value: str) -> str:
    return normalize_space(value).lower()


def clean_query(query: str) -> str:
    return normalize_text(query)


def canonicalize_column_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())
