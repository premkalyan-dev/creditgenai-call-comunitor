from __future__ import annotations

import argparse
import base64
import io
import sys
from types import SimpleNamespace

from app import create_app
from app.services.audio import build_audio_payload, transcribe_audio_bytes
from tts import (
    DEFAULT_TTS_MODEL,
    DEFAULT_TTS_RESPONSE_FORMAT,
    DEFAULT_TTS_VOICE,
    merge_wav_chunks,
    speak,
    split_text_for_tts,
)


def make_wav_bytes(frames: bytes) -> bytes:
    buffer = io.BytesIO()
    with io.BytesIO() as _:
        pass
    import wave

    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(24000)
        wav_file.writeframes(frames)
    return buffer.getvalue()


def test_speak_uses_openai_tts_defaults(monkeypatch) -> None:
    captured: dict[str, str] = {}

    class FakeSpeechApi:
        def create(self, *, model: str, voice: str, input: str, response_format: str):
            captured["model"] = model
            captured["voice"] = voice
            captured["input"] = input
            captured["response_format"] = response_format
            return SimpleNamespace(content=make_wav_bytes(b"\x01\x00\x02\x00"))

    fake_client = SimpleNamespace(audio=SimpleNamespace(speech=FakeSpeechApi()))
    monkeypatch.setattr("tts.get_tts_client", lambda: fake_client)

    audio_bytes = speak("Testing OpenAI TTS")

    assert audio_bytes.startswith(b"RIFF")
    assert captured == {
        "model": DEFAULT_TTS_MODEL,
        "voice": DEFAULT_TTS_VOICE,
        "input": "Testing OpenAI TTS",
        "response_format": DEFAULT_TTS_RESPONSE_FORMAT,
    }


def test_split_text_for_tts_breaks_long_text_into_safe_chunks() -> None:
    text = ("First sentence. " * 200).strip()

    chunks = split_text_for_tts(text, max_chars=120)

    assert len(chunks) > 1
    assert all(len(chunk) <= 120 for chunk in chunks)


def test_merge_wav_chunks_combines_multiple_audio_parts() -> None:
    merged = merge_wav_chunks(
        [
            make_wav_bytes(b"\x01\x00\x02\x00"),
            make_wav_bytes(b"\x03\x00\x04\x00"),
        ]
    )

    assert merged.startswith(b"RIFF")
    assert len(merged) > len(make_wav_bytes(b"\x01\x00\x02\x00"))


def test_speak_splits_long_text_into_multiple_tts_requests(monkeypatch) -> None:
    calls: list[str] = []

    class FakeSpeechApi:
        def create(self, *, model: str, voice: str, input: str, response_format: str):
            calls.append(input)
            return SimpleNamespace(content=make_wav_bytes(b"\x01\x00\x02\x00"))

    fake_client = SimpleNamespace(audio=SimpleNamespace(speech=FakeSpeechApi()))
    monkeypatch.setattr("tts.get_tts_client", lambda: fake_client)

    long_text = ("Loan update. " * 500).strip()
    audio_bytes = speak(long_text)

    assert audio_bytes.startswith(b"RIFF")
    assert len(calls) > 1
    assert all(call.strip() for call in calls)


def test_transcribe_audio_bytes_uses_expected_whisper_settings() -> None:
    captured: dict[str, object] = {}

    class FakeSegment:
        def __init__(self, text: str) -> None:
            self.text = text

    class FakeWhisperModel:
        def transcribe(self, audio_stream: io.BytesIO, **kwargs):
            captured["audio_bytes"] = audio_stream.read()
            captured["kwargs"] = kwargs
            return [FakeSegment("hello"), FakeSegment("world")], None

    transcript = transcribe_audio_bytes(
        FakeWhisperModel(),
        b"sample-audio",
        beam_size=1,
        language="en",
    )

    assert transcript == "hello world"
    assert captured["audio_bytes"] == b"sample-audio"
    assert captured["kwargs"] == {
        "beam_size": 1,
        "language": "en",
        "vad_filter": True,
        "condition_on_previous_text": False,
        "without_timestamps": True,
        "temperature": 0.0,
    }


def test_build_audio_payload_returns_base64_encoded_mp3(monkeypatch) -> None:
    monkeypatch.setattr(
        "app.services.audio.get_tts_settings",
        lambda: {
            "provider": "openai",
            "model": "gpt-4o-mini-tts",
            "voice": "alloy",
            "response_format": "wav",
            "has_api_key": True,
        },
    )
    monkeypatch.setattr("app.services.audio.speak", lambda reply: b"wav-bytes")

    audio_payload, tts_ms = build_audio_payload("Reply text")

    assert audio_payload == {
        "base64": base64.b64encode(b"wav-bytes").decode("ascii"),
        "mime_type": "audio/wav",
        "error": None,
        "debug": {
            "provider": "openai",
            "model": "gpt-4o-mini-tts",
            "voice": "alloy",
            "response_format": "wav",
            "has_api_key": True,
        },
    }
    assert isinstance(tts_ms, int)
    assert tts_ms >= 0


def test_build_audio_payload_reports_missing_api_key_debug(monkeypatch) -> None:
    monkeypatch.setattr(
        "app.services.audio.get_tts_settings",
        lambda: {
            "provider": "openai",
            "model": "gpt-4o-mini-tts",
            "voice": "alloy",
            "response_format": "wav",
            "has_api_key": False,
        },
    )

    def fail_speak(reply: str) -> bytes:
        raise RuntimeError("OPENAI_API_KEY_STT is not set. Add it to your environment or .env file.")

    monkeypatch.setattr("app.services.audio.speak", fail_speak)

    audio_payload, tts_ms = build_audio_payload("Reply text")

    assert audio_payload == {
        "base64": None,
        "mime_type": "audio/wav",
        "error": "OPENAI_API_KEY_STT is not set. Add it to your environment or .env file.",
        "debug": {
            "provider": "openai",
            "model": "gpt-4o-mini-tts",
            "voice": "alloy",
            "response_format": "wav",
            "has_api_key": False,
        },
    }
    assert isinstance(tts_ms, int)
    assert tts_ms >= 0


def test_chat_endpoint_runs_stt_and_tts_pipeline(monkeypatch) -> None:
    fake_faster_whisper = SimpleNamespace(WhisperModel=lambda *args, **kwargs: object())
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_faster_whisper)

    def fake_search_db_context(query: str, limit: int):
        assert query == "car loan"
        assert limit == 4
        return {
            "items": [
                {
                    "bank_name": "Bank A",
                    "loan_type": "Car Loan",
                    "description": "Fast car loan",
                }
            ],
            "error": None,
            "intent": {"cleaned_query": "car loan", "loan_types": ["Car Loan"]},
            "bank_mentions": [],
            "strategy": "hybrid",
            "context": "[1]\nBank Name: Bank A",
            "debug": {
                "vector_used": "YES",
                "query_embedding_generated": "YES",
                "sql_query_used": "SELECT ... ORDER BY embedding <=> %s::vector ASC LIMIT %s",
                "filters_applied": ["loan_type"],
                "retrieval_type": "HYBRID",
            },
        }

    monkeypatch.setattr("app.routes.api.search_db_context", fake_search_db_context)
    monkeypatch.setattr(
        "app.routes.api.transcribe_audio_bytes",
        lambda whisper_model, audio_bytes, beam_size, language: "Car loan",
    )
    monkeypatch.setattr(
        "app.routes.api.ask_llm",
        lambda api_url, model, user_query, selected_db_records: "Approved car loan response",
    )
    monkeypatch.setattr(
        "app.services.audio.get_tts_settings",
        lambda: {
            "provider": "openai",
            "model": "gpt-4o-mini-tts",
            "voice": "alloy",
            "response_format": "wav",
            "has_api_key": True,
        },
    )
    monkeypatch.setattr("app.services.audio.speak", lambda reply: b"reply-audio")

    args = argparse.Namespace(
        whisper_model="tiny",
        whisper_device="cpu",
        compute_type="int8",
        beam_size=1,
        whisper_language="en",
        model="test-llm",
        api_url="https://example.com",
        rag_debug=False,
    )
    app = create_app(args)
    app.config["TESTING"] = True
    app.config["DB_ENABLED"] = True
    app.config["DB_TABLE"] = "loan_policies"
    app.config["DB_RESULT_LIMIT"] = 4

    with app.test_client() as client:
        response = client.post(
            "/api/chat",
            data={"audio": (io.BytesIO(b"fake-webm-audio"), "voice.webm")},
            content_type="multipart/form-data",
        )

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["transcript"] == "Car loan"
    assert payload["reply"] == "Approved car loan response"
    assert payload["transcript_source"] == "whisper"
    assert payload["audio"] == {
        "base64": base64.b64encode(b"reply-audio").decode("ascii"),
        "mime_type": "audio/wav",
        "error": None,
        "debug": {
            "provider": "openai",
            "model": "gpt-4o-mini-tts",
            "voice": "alloy",
            "response_format": "wav",
            "has_api_key": True,
        },
    }
    assert payload["search"]["matches"] == 1
    assert payload["search"]["using_db_data"] is True
    assert "tts_ms" in payload["timings"]
