from __future__ import annotations

import logging
import os
import socket
import sys
import time
from logging.handlers import RotatingFileHandler
from typing import Any, Callable

import urllib3.util.connection

urllib3.util.connection.allowed_gai_family = lambda: socket.AF_INET

import telebot
import telebot.apihelper as apihelper
from dotenv import load_dotenv
from telebot.types import Message

from hay_v2_bot.logging_utils import (
    attach_redaction,
    configure_third_party_loggers,
    log_level,
    redact,
)
from haystack_agent import PersonalAssistant

load_dotenv()

LOG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bot.log")
LOG_MAX_BYTES = 5 * 1024 * 1024
LOG_BACKUP_COUNT = 3
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s [%(filename)s:%(lineno)d]: %(message)s"
SEND_RETRY_DELAY = 2

apihelper.CONNECT_TIMEOUT = 10
apihelper.READ_TIMEOUT = 60
apihelper.RETRY_ON_ERROR = True
apihelper.MAX_RETRIES = 3
apihelper.RETRY_ENGINE = 1
apihelper.RETRY_TIMEOUT = SEND_RETRY_DELAY


def setup_logging() -> logging.Logger:
    log = logging.getLogger(__name__)
    level = log_level()
    log.setLevel(level)
    log.propagate = False
    formatter = logging.Formatter(LOG_FORMAT)

    if not any(getattr(handler, "_app_console", False) for handler in log.handlers):
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler._app_console = True
        stream_handler.setFormatter(formatter)
        attach_redaction(stream_handler)
        log.addHandler(stream_handler)

    if not any(getattr(handler, "_app_file", False) for handler in log.handlers):
        file_handler = RotatingFileHandler(
            LOG_FILE,
            maxBytes=LOG_MAX_BYTES,
            backupCount=LOG_BACKUP_COUNT,
            encoding="utf-8",
        )
        file_handler._app_file = True
        file_handler.setFormatter(formatter)
        attach_redaction(file_handler)
        log.addHandler(file_handler)

    root = logging.getLogger()
    root.setLevel(level)
    if not any(getattr(handler, "_app_root_console", False) for handler in root.handlers):
        root_handler = logging.StreamHandler(sys.stdout)
        root_handler._app_root_console = True
        root_handler.setFormatter(formatter)
        attach_redaction(root_handler)
        root.addHandler(root_handler)

    configure_third_party_loggers()
    return log


logger = setup_logging()
logger.info("Telegram API requests are forced to IPv4")

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

WELCOME_MESSAGE = (
    "Привет! Я помощник с долговременной памятью. "
    "Просто пиши мне — я запоминаю важную информацию о тебе и учитываю её в ответах. "
    "Команда /help показывает эту справку."
)

if not TELEGRAM_BOT_TOKEN:
    raise ValueError("TELEGRAM_BOT_TOKEN is not set")

bot = telebot.TeleBot(TELEGRAM_BOT_TOKEN)
logger.info("Initializing PersonalAssistant with model=%s", OPENAI_MODEL)
assistant = PersonalAssistant()
logger.info(
    "Bot initialized: mode=haystack model=%s index=%s",
    OPENAI_MODEL,
    assistant.index_name,
)


def _send_with_retry(method: Callable[..., Any], chat_id: int, content: Any) -> Any:
    method_name = getattr(method, "__name__", "send")
    for attempt in (1, 2):
        try:
            return method(chat_id, content)
        except Exception:
            logger.warning(
                "Telegram send failed: attempt=%s/2 method=%s chat=%s content=%s",
                attempt,
                method_name,
                chat_id,
                redact(content),
            )
            if attempt == 1:
                time.sleep(SEND_RETRY_DELAY)
                continue
            raise
    raise RuntimeError("Unreachable")


@bot.message_handler(func=lambda message: True)
def handle_message(message: Message) -> None:
    text = message.text or ""
    user_id = message.from_user.id
    chat_id = message.chat.id
    reply: str | None = None
    photo_url: str | None = None

    logger.info(
        "Incoming message: user=%s chat=%s username=%s text=%s",
        user_id,
        chat_id,
        getattr(message.from_user, "username", None),
        redact(text),
    )

    if not text.strip():
        logger.info("Ignoring non-text message: user=%s chat=%s content=%s", user_id, chat_id, redact(text))
        _send_with_retry(bot.send_message, chat_id, "Я понимаю только текстовые сообщения.")
        return

    if text.startswith("/"):
        command = text.split(maxsplit=1)[0].split("@", 1)[0].lower()
        logger.info("Command: user=%s chat=%s command=%s text=%s", user_id, chat_id, command, redact(text))
        if command in ("/start", "/help"):
            _send_with_retry(bot.send_message, chat_id, WELCOME_MESSAGE)
            return
        _send_with_retry(
            bot.send_message,
            chat_id,
            "Неизвестная команда. Просто напишите мне сообщение.",
        )
        return

    try:
        reply, photo_url = assistant.handle(
            user_id,
            text,
            chat_id=chat_id,
            username=getattr(message.from_user, "username", None),
            first_name=getattr(message.from_user, "first_name", None),
        )
        logger.info(
            "Generated reply: user=%s chat=%s reply=%s photo_url=%s",
            user_id,
            chat_id,
            redact(reply),
            redact(photo_url),
        )
        _send_with_retry(bot.send_message, chat_id, reply)
        if photo_url:
            _send_with_retry(bot.send_photo, chat_id, photo_url)
        logger.info("Reply sent: user=%s chat=%s", user_id, chat_id)
    except Exception:
        logger.exception(
            "Failed to handle message: user=%s chat=%s incoming_text=%s generated_reply=%s",
            user_id,
            chat_id,
            redact(text),
            redact(reply),
        )
        try:
            _send_with_retry(
                bot.send_message,
                chat_id,
                "Что-то пошло не так. Попробуйте ещё раз.",
            )
        except Exception:
            logger.exception("Failed to send error notice to chat=%s", chat_id)


if __name__ == "__main__":
    logger.info("Starting Telegram bot")
    bot.infinity_polling()
