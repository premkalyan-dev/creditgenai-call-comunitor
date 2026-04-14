from __future__ import annotations

import base64
import logging
import os
import time
from io import BytesIO
from typing import Any

import openai
from tts import DEFAULT_TTS_MIME_TYPE, get_tts_settings, speak

from app.services.usage_tracker import record_error, record_stt_usage

LOGGER = logging.getLogger(__name__)


def transcribe_audio_bytes(
    audio_bytes: bytes,
    whisper_model: Any = None,
    *_legacy_args: Any,
) -> str:
    # Keep accepting the legacy positional call shape:
    # transcribe_audio_bytes(whisper_model, audio_bytes, beam_size, language)
    if isinstance(audio_bytes, (bytes, bytearray)):
        raw_audio_bytes = bytes(audio_bytes)
        _ = whisper_model
    elif isinstance(whisper_model, (bytes, bytearray)):
        raw_audio_bytes = bytes(whisper_model)
        _ = audio_bytes
    else:
        raise TypeError("transcribe_audio_bytes expected audio bytes.")

    try:
        api_key = os.getenv("OPENAI_API_KEY_STT", "").strip()
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY_STT is not set")
        client = openai.OpenAI(api_key=api_key)
        audio_file = BytesIO(raw_audio_bytes)
        audio_file.name = "audio.wav"
        transcript = client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
        )
        record_stt_usage("stt/whisper-1", len(raw_audio_bytes) / 16000)
        return transcript.text
    except Exception:
        record_error("stt/whisper-1")
        raise


def build_audio_payload(reply: str) -> tuple[dict[str, Any], int]:
    started_at = time.perf_counter()
    debug = get_tts_settings()
    try:
        audio_bytes = speak(reply)
        return (
            {
                "base64": base64.b64encode(audio_bytes).decode("ascii"),
                "mime_type": DEFAULT_TTS_MIME_TYPE,
                "error": None,
                "debug": debug,
            },
            round((time.perf_counter() - started_at) * 1000),
        )
    except Exception as exc:
        LOGGER.exception("OpenAI TTS generation failed", extra={"tts_debug": debug})
        return (
            {
                "base64": None,
                "mime_type": DEFAULT_TTS_MIME_TYPE,
                "error": str(exc),
                "debug": debug,
            },
            round((time.perf_counter() - started_at) * 1000),
        )
