from __future__ import annotations

import logging
import time
from typing import Any

from hay_v2_bot.logging_utils import redact

logger = logging.getLogger(__name__)

SEND_RETRY_DELAY = 2


def _send_with_retry(method: Any, name: str, chat_id: int, content: Any) -> Any:
    for attempt in (1, 2):
        try:
            return method(chat_id, content)
        except Exception:
            logger.warning(
                "Telegram send failed: attempt=%s/2 method=%s chat=%s content=%s",
                attempt,
                name,
                chat_id,
                redact(content),
            )
            if attempt == 1:
                time.sleep(SEND_RETRY_DELAY)
                continue
            raise
    raise RuntimeError("Unreachable")


def send_message(bot: Any, chat_id: int, text: str) -> Any:
    return _send_with_retry(bot.send_message, "send_message", chat_id, text)


def send_photo(bot: Any, chat_id: int, photo_url: str) -> Any:
    return _send_with_retry(bot.send_photo, "send_photo", chat_id, photo_url)
