from __future__ import annotations

import argparse
import os

from main import DEFAULT_LLM_MODEL, ask_llm, format_llm_error_for_logs, load_env_file


DEFAULT_RECORDS = [
    {
        "bank_name": "SBI",
        "loan_type": "Personal Loan",
        "interest_rate": "10.50%",
    },
    {
        "bank_name": "HDFC Bank",
        "loan_type": "Personal Loan",
        "interest_rate": "11.20%",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a live OpenAI LLM health check using the configured model."
    )
    parser.add_argument(
        "--env",
        default=".env",
        help="Path to the env file to load before the health check.",
    )
    parser.add_argument(
        "--model",
        default="",
        help="Optional model override. Defaults to OPENAI_LLM_MODEL from env.",
    )
    parser.add_argument(
        "--query",
        default="Need a low interest personal loan",
        help="Prompt query used for the health check.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_env_file(args.env)

    api_key = os.getenv("OPENAI_API_KEY_LLM", "").strip()
    if not api_key:
        print("HEALTHCHECK_ERROR")
        print("Missing OPENAI_API_KEY_LLM in the loaded environment.")
        return 2

    model = args.model.strip() or os.getenv("OPENAI_LLM_MODEL", DEFAULT_LLM_MODEL).strip()

    print("HEALTHCHECK_START")
    print(f"MODEL: {model}")
    try:
        reply = ask_llm(
            "",
            model,
            args.query,
            DEFAULT_RECORDS,
        )
    except Exception as exc:
        print("HEALTHCHECK_ERROR")
        print(format_llm_error_for_logs(exc))
        return 1

    print("HEALTHCHECK_OK")
    print(reply)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
