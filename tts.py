from __future__ import annotations

import io
import os
import re
import wave
from functools import lru_cache
from pathlib import Path

from openai import OpenAI

DEFAULT_TTS_MODEL = "gpt-4o-mini-tts"
DEFAULT_TTS_VOICE = "marin"
DEFAULT_TTS_RESPONSE_FORMAT = "wav"
DEFAULT_TTS_MIME_TYPE = "audio/wav"
DEFAULT_TTS_MAX_CHARS = 2500


def load_tts_env_file(env_path: str = ".env") -> None:
    path = Path(env_path)
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@lru_cache(maxsize=1)
def get_tts_client() -> OpenAI:
    load_tts_env_file()
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Add it to your environment or .env file."
        )

    return OpenAI(api_key=api_key)


def get_tts_settings() -> dict[str, str | bool]:
    load_tts_env_file()
    return {
        "provider": "openai",
        "model": os.getenv("OPENAI_TTS_MODEL", DEFAULT_TTS_MODEL),
        "voice": os.getenv("OPENAI_TTS_VOICE", DEFAULT_TTS_VOICE),
        "response_format": DEFAULT_TTS_RESPONSE_FORMAT,
        "has_api_key": bool(os.getenv("OPENAI_API_KEY", "").strip()),
    }


def split_text_for_tts(text: str, max_chars: int = DEFAULT_TTS_MAX_CHARS) -> list[str]:
    cleaned_text = re.sub(r"\s+", " ", text).strip()
    if not cleaned_text:
        return []

    if len(cleaned_text) <= max_chars:
        return [cleaned_text]

    sentences = re.split(r"(?<=[.!?])\s+", cleaned_text)
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        if len(sentence) > max_chars:
            words = sentence.split()
            current_words: list[str] = []
            current_length = 0
            for word in words:
                extra = len(word) + (1 if current_words else 0)
                if current_words and current_length + extra > max_chars:
                    chunks.append(" ".join(current_words))
                    current_words = [word]
                    current_length = len(word)
                else:
                    current_words.append(word)
                    current_length += extra
            if current_words:
                if current:
                    chunks.append(current)
                    current = ""
                chunks.append(" ".join(current_words))
            continue

        candidate = sentence if not current else f"{current} {sentence}"
        if len(candidate) > max_chars:
            chunks.append(current)
            current = sentence
        else:
            current = candidate

    if current:
        chunks.append(current)

    return chunks


def merge_wav_chunks(chunks: list[bytes]) -> bytes:
    if not chunks:
        raise ValueError("No WAV chunks were provided.")
    if len(chunks) == 1:
        return chunks[0]

    output = io.BytesIO()
    wav_format = None
    with wave.open(output, "wb") as target_wav:
        for chunk in chunks:
            with wave.open(io.BytesIO(chunk), "rb") as source_wav:
                current_format = (
                    source_wav.getnchannels(),
                    source_wav.getsampwidth(),
                    source_wav.getframerate(),
                    source_wav.getcomptype(),
                    source_wav.getcompname(),
                )
                if wav_format is None:
                    wav_format = current_format
                    target_wav.setnchannels(source_wav.getnchannels())
                    target_wav.setsampwidth(source_wav.getsampwidth())
                    target_wav.setframerate(source_wav.getframerate())
                    target_wav.setcomptype(
                        source_wav.getcomptype(),
                        source_wav.getcompname(),
                    )
                elif current_format != wav_format:
                    raise ValueError("TTS WAV chunks have incompatible audio parameters.")
                target_wav.writeframes(source_wav.readframes(source_wav.getnframes()))
    return output.getvalue()


def speak(
    text: str,
    model: str | None = None,
    voice: str | None = None,
) -> bytes:
    cleaned_text = text.strip()
    if not cleaned_text:
        raise ValueError("No text was provided for TTS.")

    client = get_tts_client()
    text_chunks = split_text_for_tts(cleaned_text)
    audio_chunks: list[bytes] = []
    for chunk in text_chunks:
        response = client.audio.speech.create(
            model=model or os.getenv("OPENAI_TTS_MODEL", DEFAULT_TTS_MODEL),
            voice=voice or os.getenv("OPENAI_TTS_VOICE", DEFAULT_TTS_VOICE),
            input=chunk,
            response_format=DEFAULT_TTS_RESPONSE_FORMAT,
        )
        audio_chunks.append(response.content)

    return merge_wav_chunks(audio_chunks)
