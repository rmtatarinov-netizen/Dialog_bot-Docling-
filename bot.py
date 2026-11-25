from __future__ import annotations

import logging
import os
import socket
import time
from collections import defaultdict, deque
from logging.handlers import RotatingFileHandler
from typing import Any

import urllib3.util.connection

urllib3.util.connection.allowed_gai_family = lambda: socket.AF_INET

import telebot
from dotenv import load_dotenv
from openai import OpenAI
from telebot.types import Message

from pinecone_manager import PineconeManager

load_dotenv()

LOG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bot.log")
LOG_MAX_BYTES = 5 * 1024 * 1024
LOG_BACKUP_COUNT = 3
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def setup_logging() -> logging.Logger:
    log = logging.getLogger(__name__)
    log.setLevel(logging.INFO)
    log.propagate = False
    if log.handlers:
        return log

    formatter = logging.Formatter(LOG_FORMAT)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    file_handler = RotatingFileHandler(
        LOG_FILE,
        maxBytes=LOG_MAX_BYTES,
        backupCount=LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    log.addHandler(stream_handler)
    log.addHandler(file_handler)
    return log


logger = setup_logging()
logger.debug("Telegram API requests are forced to IPv4")

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
PROXYAPI_API_KEY = os.getenv("PROXYAPI_API_KEY")
PROXYAPI_BASE_URL = os.getenv("PROXYAPI_BASE_URL")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

MEMORY_TOP_K = 5
HISTORY_LIMIT = 10
MAX_FACT_LENGTH = 500

SYSTEM_PROMPT = (
    "Ты дружелюбный помощник в Telegram. Отвечай на языке собеседника. "
    "Используй раздел «Известное о пользователе», когда он помогает ответить, "
    "но не выдумывай фактов, которых там нет."
)

WELCOME_MESSAGE = (
    "Привет! Я помощник с долговременной памятью. "
    "Просто пиши мне — я запоминаю важную информацию о тебе и учитываю её в ответах. "
    "Команда /help показывает эту справку."
)

if not TELEGRAM_BOT_TOKEN:
    raise ValueError("TELEGRAM_BOT_TOKEN is not set")
if not PROXYAPI_API_KEY or not PROXYAPI_BASE_URL:
    raise ValueError("PROXYAPI_API_KEY and PROXYAPI_BASE_URL must be set")

bot = telebot.TeleBot(TELEGRAM_BOT_TOKEN)
memory = PineconeManager()
llm = OpenAI(api_key=PROXYAPI_API_KEY, base_url=PROXYAPI_BASE_URL)
logger.info(
    "Bot initialized: model=%s index=%s",
    OPENAI_MODEL,
    getattr(memory, "index_name", "unknown"),
)
histories: dict[int, deque[dict[str, str]]] = defaultdict(
    lambda: deque(maxlen=HISTORY_LIMIT)
)


def user_namespace(user_id: int) -> str:
    return f"user_{user_id}"


def build_context(matches: list[dict[str, Any]]) -> str:
    facts: list[str] = []
    for match in matches:
        metadata = match.get("metadata") or {}
        text = metadata.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        fact = " ".join(text.split())
        if len(fact) > MAX_FACT_LENGTH:
            fact = fact[:MAX_FACT_LENGTH] + "…"
        if fact not in facts:
            facts.append(fact)
    logger.debug("Built context from %d facts", len(facts))
    return "\n".join(f"- {fact}" for fact in facts)


def ask_assistant(user_id: int, text: str, context: str) -> str:
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if context:
        messages.append(
            {"role": "system", "content": "Известное о пользователе:\n" + context}
        )
    messages.extend(histories[user_id])
    messages.append({"role": "user", "content": text})

    logger.debug(
        "LLM request model=%s facts=%d history=%d",
        OPENAI_MODEL,
        len(context.splitlines()) if context else 0,
        len(histories[user_id]),
    )
    response = llm.chat.completions.create(model=OPENAI_MODEL, messages=messages)
    content = response.choices[0].message.content
    reply = (
        content.strip()
        if isinstance(content, str) and content.strip()
        else "Не смог сформулировать ответ."
    )

    history = histories[user_id]
    history.append({"role": "user", "content": text})
    history.append({"role": "assistant", "content": reply})
    logger.debug("LLM reply length=%d user=%s", len(reply), user_id)
    return reply


@bot.message_handler(func=lambda message: True)
def handle_message(message: Message) -> None:
    text = message.text
    if not text or not text.strip():
        logger.debug("Ignoring non-text message from user=%s", message.from_user.id)
        bot.send_message(message.chat.id, "Я понимаю только текстовые сообщения.")
        return

    if text.startswith("/"):
        command = text.split(maxsplit=1)[0].split("@", 1)[0].lower()
        logger.debug("Command %s from user=%s", command, message.from_user.id)
        if command in ("/start", "/help"):
            bot.send_message(message.chat.id, WELCOME_MESSAGE)
            return
        bot.send_message(
            message.chat.id,
            "Неизвестная команда. Просто напишите мне сообщение.",
        )
        return

    user_id = message.from_user.id
    namespace = user_namespace(user_id)
    logger.debug("Incoming message from user=%s chat=%s", user_id, message.chat.id)
    try:
        matches = memory.query_by_text(text, top_k=MEMORY_TOP_K, namespace=namespace)
        logger.debug("Retrieved %d memories for user=%s", len(matches), user_id)
        context = build_context(matches)
        saved = memory.remember(
            text,
            metadata={
                "user_id": user_id,
                "chat_id": message.chat.id,
                "username": getattr(message.from_user, "username", None),
                "first_name": getattr(message.from_user, "first_name", None),
                "role": "user",
                "source": "telegram",
                "timestamp": int(time.time()),
            },
            namespace=namespace,
            on_duplicate="update",
        )
        logger.info(
            "Memory status: action: %s | score: %.4f | id: %s | matched_id: %s | user=%s | text=%r",
            saved["action"],
            saved["score"] if saved["score"] is not None else float("nan"),
            saved["id"],
            saved["matched_id"],
            user_id,
            text,
        )
        reply = ask_assistant(user_id, text, context)
        bot.send_message(message.chat.id, reply)
        logger.debug("Reply sent to chat=%s", message.chat.id)
    except Exception:
        logger.exception("Failed to handle message from user %s", user_id)
        bot.send_message(
            message.chat.id,
            "Что-то пошло не так. Попробуйте ещё раз.",
        )


if __name__ == "__main__":
    logger.info("Starting Telegram bot")
    bot.infinity_polling()
