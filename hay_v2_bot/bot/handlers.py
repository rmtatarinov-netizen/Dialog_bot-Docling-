from __future__ import annotations

import logging
from typing import Any

from hay_v2_bot.bot.service import BotService
from hay_v2_bot.bot.telegram_send import send_message, send_photo
from hay_v2_bot.logging_utils import redact

logger = logging.getLogger(__name__)

WELCOME_MESSAGE = (
    "Привет! Я помощник с долговременной памятью. Просто пиши мне — я запоминаю важную "
    "информацию о тебе и учитываю её в ответах. Можно присылать PDF, DOCX и другие документы: "
    "я изучу их и помогу обсудить. Команда /help показывает эту справку."
)


def register_handlers(bot: Any, service: BotService) -> None:
    @bot.message_handler(commands=["start", "help"])
    def help_handler(message: Any) -> None:
        logger.info(
            "Help command: user=%s chat=%s text=%s",
            message.from_user.id,
            message.chat.id,
            redact(message.text),
        )
        send_message(bot, message.chat.id, WELCOME_MESSAGE)

    @bot.message_handler(content_types=["document"])
    def document_handler(message: Any) -> None:
        logger.info(
            "Document handler: user=%s chat=%s text=%s",
            message.from_user.id,
            message.chat.id,
            redact(getattr(message, "caption", None)),
        )
        try:
            service.handle_document(bot, message)
        except Exception:
            logger.exception("Document handler failed: user=%s", message.from_user.id)
            send_message(bot, message.chat.id, "Не удалось обработать запрос.")

    @bot.message_handler(func=lambda message: bool(message.text) and message.text.startswith("/"))
    def unknown_command_handler(message: Any) -> None:
        logger.info(
            "Unknown command: user=%s chat=%s text=%s",
            message.from_user.id,
            message.chat.id,
            redact(message.text),
        )
        send_message(
            bot,
            message.chat.id,
            "Неизвестная команда. Просто напишите мне сообщение или пришлите документ.",
        )

    @bot.message_handler(func=lambda message: bool(message.text) and not message.text.startswith("/"))
    def text_handler(message: Any) -> None:
        user = message.from_user
        try:
            reply = service.handle_text(
                user.id,
                message.text,
                chat_id=message.chat.id,
                username=getattr(user, "username", None),
                first_name=getattr(user, "first_name", None),
            )
            send_message(bot, message.chat.id, reply.text)
            if reply.photo_url:
                send_photo(bot, message.chat.id, reply.photo_url)
            logger.info(
                "Reply sent: user=%s chat=%s reply=%s",
                user.id,
                message.chat.id,
                redact(reply.text),
            )
        except Exception:
            logger.exception(
                "Text handler failed: user=%s chat=%s text=%s",
                user.id,
                message.chat.id,
                redact(message.text),
            )
            send_message(bot, message.chat.id, "Что-то пошло не так. Попробуйте ещё раз.")
