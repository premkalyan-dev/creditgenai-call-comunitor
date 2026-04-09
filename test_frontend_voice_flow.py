from pathlib import Path


TEMPLATE_PATH = Path("templates/index.html")


def read_template() -> str:
    return TEMPLATE_PATH.read_text(encoding="utf-8")


def test_voice_flow_uses_three_second_silence_timeout() -> None:
    template = read_template()

    assert "const SILENCE_DURATION_MS = 3000;" in template
    assert "scheduleSilenceTimeout(SILENCE_DURATION_MS);" in template
    assert "stopRecording();" in template


def test_speech_recognition_refreshes_auto_submit_timer() -> None:
    template = read_template()

    assert "function noteSpeechActivity()" in template
    assert "noteSpeechActivity();" in template
    assert "recognition.onresult = (event) => {" in template


def test_frontend_is_voice_only() -> None:
    template = read_template()

    assert 'id="voiceButton"' in template
    assert 'id="textInput"' not in template
    assert "sendTextQuery" not in template
