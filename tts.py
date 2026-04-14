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
DEFAULT_TTS_MAX_CHARS = 800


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
    api_key = os.getenv("OPENAI_API_KEY_TTS", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY_TTS is not set")

    return OpenAI(api_key=api_key)


def get_tts_settings() -> dict[str, str | bool]:
    load_tts_env_file()
    return {
        "provider": "openai",
        "model": os.getenv("OPENAI_TTS_MODEL", DEFAULT_TTS_MODEL),
        "voice": os.getenv("OPENAI_TTS_VOICE", DEFAULT_TTS_VOICE),
        "response_format": DEFAULT_TTS_RESPONSE_FORMAT,
        "has_api_key": bool(os.getenv("OPENAI_API_KEY_TTS", "").strip()),
    }


def _is_sentence_boundary(text: str, index: int) -> bool:
    punctuation = text[index]
    if punctuation not in ".?!":
        return False

    next_index = index + 1
    if next_index < len(text) and not text[next_index].isspace():
        return False

    if punctuation == "." and index > 0 and text[index - 1].isdigit():
        probe_index = next_index
        while probe_index < len(text) and text[probe_index].isspace():
            probe_index += 1
        if probe_index >= len(text):
            return False
        return text[probe_index].isupper()

    return True


def _split_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    start = 0

    for index, char in enumerate(text):
        if not _is_sentence_boundary(text, index):
            continue

        sentence = text[start : index + 1].strip()
        if sentence:
            sentences.append(sentence)

        start = index + 1
        while start < len(text) and text[start].isspace():
            start += 1

    if not sentences:
        return [text]

    trailing = text[start:].strip()
    if trailing:
        sentences.append(trailing)

    merged_sentences: list[str] = []
    pending_marker = ""
    for sentence in sentences:
        if re.fullmatch(r"\d+\.", sentence):
            pending_marker = sentence
            continue
        if pending_marker:
            merged_sentences.append(f"{pending_marker} {sentence}".strip())
            pending_marker = ""
        else:
            merged_sentences.append(sentence)
    if pending_marker:
        merged_sentences.append(pending_marker)

    return merged_sentences


def _find_long_sentence_split_index(sentence: str, max_chars: int) -> int | None:
    preferred_index = max(
        sentence.rfind(",", 0, max_chars),
        sentence.rfind(";", 0, max_chars),
    )
    if preferred_index > 0:
        return preferred_index + 1

    trailing_match = re.search(r"[,;]", sentence[max_chars:])
    if trailing_match is None:
        return None
    return max_chars + trailing_match.start() + 1


def _split_long_sentence(sentence: str, max_chars: int) -> list[str]:
    if len(sentence) <= max_chars:
        return [sentence]

    parts: list[str] = []
    remaining = sentence.strip()
    while remaining:
        if len(remaining) <= max_chars:
            parts.append(remaining)
            break

        split_index = _find_long_sentence_split_index(remaining, max_chars)
        if split_index is None:
            parts.append(remaining)
            break

        parts.append(remaining[:split_index].strip())
        remaining = remaining[split_index:].strip()

    return [part.strip() for part in parts if part.strip()]


def split_into_sentence_chunks(text: str, max_chars: int = DEFAULT_TTS_MAX_CHARS) -> list[str]:
    """
    Split text into chunks that:
    1. Never break mid-sentence
    2. Keep each chunk under max_chars
    3. Split on . ? ! followed by space or end of string
    4. If a single sentence exceeds max_chars, split it at the nearest
       comma or semicolon before the limit
    5. Strip leading/trailing whitespace from each chunk
    6. Remove empty chunks from result
    """
    cleaned_text = re.sub(r"\s+", " ", text).strip()
    if not cleaned_text:
        return []

    if len(cleaned_text) <= max_chars:
        return [cleaned_text]

    if not any(_is_sentence_boundary(cleaned_text, index) for index in range(len(cleaned_text))):
        return [cleaned_text]

    sentences = _split_sentences(cleaned_text)
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        for sentence_part in _split_long_sentence(sentence.strip(), max_chars):
            candidate = sentence_part if not current else f"{current} {sentence_part}"
            if current and len(candidate) > max_chars:
                chunks.append(current.strip())
                current = sentence_part.strip()
            else:
                current = candidate.strip()

    if current:
        chunks.append(current.strip())

    return [chunk for chunk in chunks if chunk]


def split_text_for_tts(text: str, max_chars: int = DEFAULT_TTS_MAX_CHARS) -> list[str]:
    return split_into_sentence_chunks(text, max_chars=max_chars)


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

    try:
        from app.services.usage_tracker import record_error, record_tts_usage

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

        merged_audio = merge_wav_chunks(audio_chunks)
        record_tts_usage("tts/tts-1", len(cleaned_text))
        return merged_audio
    except Exception:
        record_error("tts/tts-1")
        raise
