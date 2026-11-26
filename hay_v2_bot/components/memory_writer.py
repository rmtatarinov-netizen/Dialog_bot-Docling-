from __future__ import annotations

import logging
from typing import Any

from haystack import component
from haystack.dataclasses import ChatMessage

from hay_v2_bot.components.memory import MemoryStore
from hay_v2_bot.logging_utils import redact

logger = logging.getLogger(__name__)


@component
class MemoryWriter:
    def __init__(self, memory_store: MemoryStore) -> None:
        self.memory_store = memory_store

    @component.output_types(written=int)
    def run(
        self,
        last_message: ChatMessage,
        user_text: str,
        user_id: int,
        chat_id: int | None = None,
        username: str | None = None,
        first_name: str | None = None,
    ) -> dict[str, Any]:
        reply = last_message.text.strip() if last_message.text else ""
        reply = reply or "Не смог сформулировать ответ."

        metadata = {
            "chat_id": chat_id,
            "username": username,
            "first_name": first_name,
        }
        self.memory_store.remember(user_id, "user", user_text, metadata)
        self.memory_store.remember(user_id, "assistant", reply)
        self.memory_store.append_history(user_id, user_text, reply)
        logger.info(
            "Memory writer saved: user=%s chat=%s user_text=%s reply=%s",
            user_id,
            chat_id,
            redact(user_text),
            redact(reply),
        )
        return {"written": 2}
