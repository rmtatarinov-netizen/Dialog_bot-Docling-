from __future__ import annotations

import io
import logging

from haystack.dataclasses import ChatMessage

from hay_v2_bot.bot import telegram_send
from hay_v2_bot.logging_utils import attach_redaction, redact


def test_redact_masks_secrets_and_keeps_full_content(monkeypatch):
    token = "123456789:ABCdefGHIjklMNOpqrsTUVwxyz123456"
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", token)
    text = (
        "Полное сообщение пользователя "
        f"tg={token} key=sk-abcdefghijklmnop "
        "PROXYAPI_API_KEY=super-secret-value"
    )

    cleaned = redact(text)

    assert "Полное сообщение пользователя" in cleaned
    assert token not in cleaned
    assert "sk-abcdefghijklmnop" not in cleaned
    assert "super-secret-value" not in cleaned
    assert cleaned.count("[REDACTED]") >= 3


def test_redacting_filter_masks_exception_traceback():
    logger = logging.getLogger("test.redaction")
    logger.setLevel(logging.ERROR)
    logger.propagate = False
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(message)s"))
    attach_redaction(handler)
    logger.handlers = [handler]

    try:
        raise RuntimeError("failure with PROXYAPI_API_KEY=super-secret-value")
    except RuntimeError:
        logger.exception("boom PROXYAPI_API_KEY=super-secret-value")

    output = stream.getvalue()
    assert "RuntimeError: failure with" in output
    assert "super-secret-value" not in output
    assert "[REDACTED]" in output


def test_send_message_retries_once_and_logs_full_content(monkeypatch, caplog):
    monkeypatch.setattr(telegram_send.time, "sleep", lambda seconds: None)

    class FlakyBot:
        def __init__(self) -> None:
            self.calls: list[tuple[int, str]] = []

        def send_message(self, chat_id: int, text: str) -> str:
            self.calls.append((chat_id, text))
            if len(self.calls) == 1:
                raise TimeoutError("read timed out")
            return "sent"

    bot = FlakyBot()
    with caplog.at_level(logging.WARNING, logger="hay_v2_bot.bot.telegram_send"):
        result = telegram_send.send_message(bot, 77, "полный текст сообщения")

    assert result == "sent"
    assert bot.calls == [(77, "полный текст сообщения"), (77, "полный текст сообщения")]
    assert "attempt=1/2" in caplog.text
    assert "полный текст сообщения" in caplog.text


def test_service_logs_full_incoming_text_and_reply(service_factory, caplog):
    generation_result = {
        "agent": {"last_message": ChatMessage.from_assistant("Полный ответ assistant'а.")}
    }
    service, _, _ = service_factory(generation_result=generation_result)

    with caplog.at_level(logging.INFO, logger="hay_v2_bot.bot.service"):
        reply = service.handle_text(42, "Полный вопрос пользователя?", chat_id=7)

    assert reply.text == "Полный ответ assistant'а."
    assert "Полный вопрос пользователя?" in caplog.text
    assert "Полный ответ assistant'а." in caplog.text
