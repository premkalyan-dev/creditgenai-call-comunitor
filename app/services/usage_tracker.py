from __future__ import annotations

import os
from copy import deepcopy
from threading import Lock
from typing import Any

from app.config import DEFAULT_LLM_MODEL

_lock = Lock()


def _empty_stats() -> dict[str, float | int]:
    return {
        "call_count": 0,
        "total_tokens": 0,
        "total_audio_seconds": 0.0,
        "total_errors": 0,
    }


def _normalize_llm_model(model: str) -> str:
    cleaned = (model or "").strip()
    if not cleaned:
        cleaned = os.getenv("OPENAI_LLM_MODEL", DEFAULT_LLM_MODEL).strip() or DEFAULT_LLM_MODEL
    if cleaned.startswith("llm/"):
        return cleaned
    return f"llm/{cleaned}"


def _default_models() -> tuple[str, str, str]:
    return (
        _normalize_llm_model(os.getenv("OPENAI_LLM_MODEL", DEFAULT_LLM_MODEL)),
        "stt/whisper-1",
        "tts/tts-1",
    )


_usage: dict[str, dict[str, float | int]] = {
    model: _empty_stats() for model in _default_models()
}


def _ensure_model_locked(model: str) -> dict[str, float | int]:
    if model not in _usage:
        _usage[model] = _empty_stats()
    return _usage[model]


def record_llm_usage(model: str, prompt_tokens: int, completion_tokens: int) -> None:
    usage_model = _normalize_llm_model(model)
    with _lock:
        stats = _ensure_model_locked(usage_model)
        stats["call_count"] += 1
        stats["total_tokens"] += max(int(prompt_tokens or 0), 0) + max(int(completion_tokens or 0), 0)


def record_stt_usage(model: str, audio_seconds: float) -> None:
    with _lock:
        stats = _ensure_model_locked(model)
        stats["call_count"] += 1
        stats["total_audio_seconds"] += max(float(audio_seconds or 0.0), 0.0)


def record_tts_usage(model: str, char_count: int) -> None:
    estimated_audio_seconds = max(float(char_count or 0), 0.0) / 15.0
    with _lock:
        stats = _ensure_model_locked(model)
        stats["call_count"] += 1
        stats["total_audio_seconds"] += estimated_audio_seconds


def record_error(model: str) -> None:
    usage_model = _normalize_llm_model(model) if model.startswith("llm/") or not model.startswith(("stt/", "tts/")) else model
    with _lock:
        stats = _ensure_model_locked(usage_model)
        stats["total_errors"] += 1


def get_usage_report() -> dict[str, Any]:
    with _lock:
        for model in _default_models():
            _ensure_model_locked(model)
        return {"models": deepcopy(_usage)}
