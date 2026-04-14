from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv as _load_dotenv
except ImportError:
    _load_dotenv = None

DEFAULT_WHISPER_MODEL = "base"
DEFAULT_LLM_MODEL = "gpt-5-nano-2025-08-07"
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


def load_env_file(env_path: str = ".env") -> None:
    path = Path(env_path)
    if not path.exists():
        return

    if _load_dotenv is not None:
        _load_dotenv(dotenv_path=path, override=False)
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


load_env_file()
