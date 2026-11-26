from __future__ import annotations

import socket
import sys
from pathlib import Path

import urllib3.util.connection

urllib3.util.connection.allowed_gai_family = lambda: socket.AF_INET

import telebot
import telebot.apihelper as apihelper

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hay_v2_bot.bot.handlers import register_handlers
from hay_v2_bot.bot.logging_setup import setup_logging
from hay_v2_bot.bot.service import build_service
from hay_v2_bot.config import Settings
from hay_v2_bot.logging_utils import redact

apihelper.CONNECT_TIMEOUT = 10
apihelper.READ_TIMEOUT = 60
apihelper.RETRY_ON_ERROR = True
apihelper.MAX_RETRIES = 3
apihelper.RETRY_ENGINE = 1
apihelper.RETRY_TIMEOUT = 2


def main() -> None:
    settings = Settings.from_env()
    log = setup_logging(settings)
    log.info(
        "Starting hay_v2_bot: model=%s embedding=%s index=%s dimension=%s",
        settings.openai_model,
        settings.embedding_model,
        settings.index_name,
        settings.dimension,
    )
    log.info("Building service: ensure_index")
    service = build_service(settings)
    log.info("Service ready: tools=%d", len(service.shared.tools))
    bot = telebot.TeleBot(settings.telegram_token)
    register_handlers(bot, service)
    log.info("Bot initialized: model=%s index=%s", settings.openai_model, settings.index_name)
    log.info("Starting Telegram polling with token=%s", redact(settings.telegram_token))
    bot.infinity_polling()


if __name__ == "__main__":
    main()
