from __future__ import annotations

import logging
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from flask import Flask

from app.config import (
    DEFAULT_DB_LIMIT,
    DEFAULT_LLM_MODEL,
    DEFAULT_WHISPER_BEAM_SIZE,
    DEFAULT_WHISPER_LANGUAGE,
    getenv_bool,
    load_env_file,
)
from app.repositories.db import db_enabled, get_db_settings, initialize_db_connection_pool
from app.routes import api_bp
from app.services.retrieval import clamp_result_limit, init_embedding_model

LOGGER = logging.getLogger(__name__)


def _build_default_args() -> Any:
    return SimpleNamespace(
        whisper_model=None,
        whisper_language=os.getenv("WHISPER_LANGUAGE", DEFAULT_WHISPER_LANGUAGE),
        whisper_device=os.getenv("WHISPER_DEVICE", "cpu"),
        compute_type=os.getenv("WHISPER_COMPUTE_TYPE", "int8"),
        beam_size=int(os.getenv("WHISPER_BEAM_SIZE", str(DEFAULT_WHISPER_BEAM_SIZE))),
        model=os.getenv(
            "OPENAI_LLM_MODEL",
            os.getenv("OPENROUTER_MODEL", DEFAULT_LLM_MODEL),
        ),
        api_url="",
        rag_debug=getenv_bool("RAG_DEBUG", False),
    )


def _validate_openai_api_keys() -> None:
    required_keys = {
        "LLM": "OPENAI_API_KEY_LLM",
        "STT": "OPENAI_API_KEY_STT",
        "TTS": "OPENAI_API_KEY_TTS",
    }
    missing_keys: list[str] = []
    for label, env_name in required_keys.items():
        is_set = bool(os.getenv(env_name, "").strip())
        LOGGER.info("%s key: %s", label, "set" if is_set else "missing")
        if not is_set:
            missing_keys.append(env_name)
    if missing_keys:
        raise RuntimeError(
            "Missing required OpenAI API keys: " + ", ".join(missing_keys)
        )


def create_app(args: Any | None = None) -> Flask:
    load_env_file()
    resolved_args = args or _build_default_args()
    _validate_openai_api_keys()

    templates_dir = Path(__file__).resolve().parent.parent / "templates"
    app = Flask(__name__, template_folder=str(templates_dir))
    app.config["MODEL_NAME"] = resolved_args.model
    app.config["WHISPER_MODEL"] = None
    app.config["WHISPER_LANGUAGE"] = resolved_args.whisper_language
    app.config["WHISPER_BEAM_SIZE"] = resolved_args.beam_size
    app.config["API_URL"] = resolved_args.api_url
    app.config["WHISPER_INSTANCE"] = None
    app.config["DB_ENABLED"] = db_enabled()
    app.config["DB_TABLE"] = get_db_settings().get("table", "")
    app.config["DB_RESULT_LIMIT"] = clamp_result_limit(
        os.getenv("DB_RESULT_LIMIT", str(DEFAULT_DB_LIMIT))
    )
    app.config["RAG_DEBUG"] = resolved_args.rag_debug

    init_embedding_model()

    if app.config["DB_ENABLED"]:
        initialize_db_connection_pool()

    app.register_blueprint(api_bp)
    return app
