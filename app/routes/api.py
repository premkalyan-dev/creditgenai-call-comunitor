from __future__ import annotations

import atexit
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Any

from flask import Blueprint, Flask, current_app, jsonify, render_template, request
from prompt import NO_DB_FALLBACK_RESPONSE
from tts import DEFAULT_TTS_MIME_TYPE, get_tts_settings

from app.services.audio import build_audio_payload, transcribe_audio_bytes
from app.services.intent import detect_query_type
from app.services.llm import (
    append_debug_reply,
    ask_llm,
    build_greeting_response,
    build_llm_fallback_reply,
    format_llm_error_for_logs,
    get_database_unavailable_reply,
)
from app.services.retrieval import search_db_context
from app.services.usage_tracker import get_usage_report
from app.utils.text import clean_query, normalize_space

api_bp = Blueprint("api", __name__)
_tts_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="tts_worker")
atexit.register(lambda: _tts_executor.shutdown(wait=False))


def generate_tts_audio(reply_text: str) -> dict[str, Any]:
    # Only pass immutable text into the worker and avoid request context access.
    audio_payload, _ = build_audio_payload(str(reply_text))
    return audio_payload


def _build_tts_error_result(message: str) -> dict[str, Any]:
    return {
        "base64": None,
        "error": message,
        "mime_type": DEFAULT_TTS_MIME_TYPE,
        "debug": get_tts_settings(),
    }


def _wait_for_tts_result(tts_future: Any, tts_start: float) -> tuple[dict[str, Any], int]:
    try:
        audio_result = tts_future.result(timeout=8)
    except FuturesTimeoutError:
        tts_future.cancel()
        audio_result = _build_tts_error_result("TTS timeout")
    except Exception as exc:
        audio_result = _build_tts_error_result(str(exc))

    tts_end = time.perf_counter()
    return audio_result, round((tts_end - tts_start) * 1000)


def process_query(app: Flask, transcript: str, transcript_source: str, stt_ms: int, conversation_history: list[dict[str, str]] | None = None) -> Any:
    started_at = time.perf_counter()
    original_query = normalize_space(transcript)
    cleaned_query = clean_query(transcript)
    if conversation_history is None:
        conversation_history = []

    if not cleaned_query:
        return jsonify({"error": "No query text was provided."}), 400

    query_type = detect_query_type(cleaned_query)
    if query_type == "greeting":
        reply = build_greeting_response()
        tts_start = time.perf_counter()
        tts_future = _tts_executor.submit(generate_tts_audio, reply)
        response_payload = {
            "transcript": original_query,
            "normalized_query": cleaned_query,
            "reply": reply,
            "transcript_source": transcript_source,
            "search": {
                "enabled": app.config["DB_ENABLED"],
                "table": app.config["DB_TABLE"],
                "matches": 0,
                "error": None,
                "strategy": "greeting",
                "intent": {"cleaned_query": cleaned_query, "loan_types": []},
                "bank_mentions": [],
                "using_db_data": False,
                "query_type": query_type,
                "debug": {
                    "vector_used": "NO",
                    "query_embedding_generated": "NO",
                    "sql_query_used": "",
                    "filters_applied": [],
                    "retrieval_type": "NONE",
                },
            },
        }
        audio, tts_ms = _wait_for_tts_result(tts_future, tts_start)
        total_ms = round((time.perf_counter() - started_at) * 1000) + stt_ms
        response_payload["audio"] = audio
        response_payload["timings"] = {
            "stt_ms": stt_ms,
            "db_ms": 0,
            "llm_ms": 0,
            "tts_ms": tts_ms,
            "tts_concurrent": True,
            "total_ms": total_ms,
        }
        return jsonify(response_payload)

    db_started_at = time.perf_counter()
    db_context = search_db_context(cleaned_query, limit=app.config["DB_RESULT_LIMIT"])
    db_ms = round((time.perf_counter() - db_started_at) * 1000)
    llm_ms = 0
    llm_error = None
    if db_context["items"]:
        llm_started_at = time.perf_counter()
        try:
            reply = ask_llm(
                app.config["API_URL"],
                app.config["MODEL_NAME"],
                original_query,
                db_context["items"],
                conversation_history=conversation_history,
            )
        except Exception as exc:
            llm_error = str(exc)
            detailed_llm_error = format_llm_error_for_logs(exc)
            print(f"LLM ERROR: {detailed_llm_error}")
            app.logger.warning("LLM request failed: %s", detailed_llm_error)
            reply = build_llm_fallback_reply(
                db_context,
                exc,
                rag_debug=False,
            )
        llm_ms = round((time.perf_counter() - llm_started_at) * 1000)
    elif db_context["error"]:
        reply = get_database_unavailable_reply(
            db_context,
            rag_debug=False,
        )
    else:
        reply = NO_DB_FALLBACK_RESPONSE
    if app.config["RAG_DEBUG"]:
        reply = append_debug_reply(
            reply,
            db_context,
            using_db_data=bool(db_context["items"]),
            llm_error=llm_error,
        )

    print(f"FINAL RESPONSE: {reply}")
    tts_start = time.perf_counter()
    tts_future = _tts_executor.submit(generate_tts_audio, reply)
    response_payload = {
        "transcript": original_query,
        "normalized_query": cleaned_query,
        "reply": reply,
        "transcript_source": transcript_source,
        "search": {
            "enabled": app.config["DB_ENABLED"],
            "table": app.config["DB_TABLE"],
            "matches": len(db_context["items"]),
            "error": db_context["error"],
            "llm_error": llm_error,
            "strategy": db_context["strategy"],
            "intent": db_context["intent"],
            "bank_mentions": db_context["bank_mentions"],
            "using_db_data": bool(db_context["items"]),
            "query_type": query_type,
            "debug": db_context.get("debug", {}),
        },
    }
    audio, tts_ms = _wait_for_tts_result(tts_future, tts_start)
    total_ms = round((time.perf_counter() - started_at) * 1000) + stt_ms
    response_payload["audio"] = audio
    response_payload["timings"] = {
        "stt_ms": stt_ms,
        "db_ms": db_ms,
        "llm_ms": llm_ms,
        "tts_ms": tts_ms,
        "tts_concurrent": True,
        "total_ms": total_ms,
    }
    return jsonify(response_payload)


@api_bp.get("/")
def index() -> str:
    return render_template(
        "index.html",
        llm_model=current_app.config["MODEL_NAME"],
        whisper_model=current_app.config["WHISPER_MODEL"],
        whisper_language=current_app.config["WHISPER_LANGUAGE"] or "auto",
        beam_size=current_app.config["WHISPER_BEAM_SIZE"],
        db_enabled=current_app.config["DB_ENABLED"],
        db_table=current_app.config["DB_TABLE"] or "not configured",
    )


@api_bp.post("/api/chat")
def chat() -> Any:
    audio_file = request.files.get("audio")
    draft_transcript = (request.form.get("draft_transcript") or "").strip()
    if audio_file is None:
        return jsonify({"error": "No audio file received."}), 400

    audio_bytes = audio_file.read()
    if not audio_bytes:
        return jsonify({"error": "The uploaded audio file is empty."}), 400

    transcript_source = "whisper"
    stt_started_at = time.perf_counter()
    if draft_transcript:
        transcript = draft_transcript
        transcript_source = "browser-live"
        stt_ms = 0
    else:
        transcript = transcribe_audio_bytes(
            current_app.config["WHISPER_INSTANCE"],
            audio_bytes,
            current_app.config["WHISPER_BEAM_SIZE"],
            current_app.config["WHISPER_LANGUAGE"],
        )
        stt_ms = round((time.perf_counter() - stt_started_at) * 1000)

    if not transcript:
        return jsonify({"error": "No speech detected. Please try again."}), 400

    import json as _json
    raw_history = (request.form.get("conversation_history") or "[]").strip()
    try:
        conversation_history = _json.loads(raw_history)
        if not isinstance(conversation_history, list):
            conversation_history = []
    except Exception:
        conversation_history = []

    return process_query(current_app, transcript, transcript_source, stt_ms, conversation_history=conversation_history)


@api_bp.post("/api/text")
def text_chat() -> Any:
    payload = request.get_json(silent=True) or {}
    query = str(payload.get("query", "")).strip()
    conversation_history = payload.get("conversation_history", [])
    return process_query(current_app, query, "text", 0, conversation_history=conversation_history)


@api_bp.get("/api/usage")
def usage() -> Any:
    return jsonify(get_usage_report())
