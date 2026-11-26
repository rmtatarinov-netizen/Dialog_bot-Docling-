from __future__ import annotations

import logging
import os
import socket
from logging.handlers import RotatingFileHandler

import urllib3.util.connection

urllib3.util.connection.allowed_gai_family = lambda: socket.AF_INET

import telebot
from dotenv import load_dotenv
from telebot.types import Message

from haystack_agent import PersonalAssistant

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
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

WELCOME_MESSAGE = (
    "Привет! Я помощник с долговременной памятью. "
    "Просто пиши мне — я запоминаю важную информацию о тебе и учитываю её в ответах. "
    "Команда /help показывает эту справку."
)

if not TELEGRAM_BOT_TOKEN:
    raise ValueError("TELEGRAM_BOT_TOKEN is not set")

bot = telebot.TeleBot(TELEGRAM_BOT_TOKEN)
assistant = PersonalAssistant()
logger.info(
    "Bot initialized: mode=haystack model=%s index=%s",
    OPENAI_MODEL,
    assistant.index_name,
)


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
    logger.debug("Incoming message from user=%s chat=%s", user_id, message.chat.id)
    try:
        reply, photo_url = assistant.handle(
            user_id,
            text,
            chat_id=message.chat.id,
            username=getattr(message.from_user, "username", None),
            first_name=getattr(message.from_user, "first_name", None),
        )
        bot.send_message(message.chat.id, reply)
        if photo_url:
            bot.send_photo(message.chat.id, photo_url)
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
