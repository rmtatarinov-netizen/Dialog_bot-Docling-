from __future__ import annotations

import logging
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from haystack.components.embedders import OpenAIDocumentEmbedder, OpenAITextEmbedder
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage
from haystack.utils import Secret

from hay_v2_bot.bot.telegram_send import send_message, send_photo
from hay_v2_bot.components.docling import build_docling_converter
from hay_v2_bot.components.index import ensure_index
from hay_v2_bot.components.memory import MemoryStore
from hay_v2_bot.components.summarizer import FileSummarizer
from hay_v2_bot.components.tools import build_tools, configure_vision
from hay_v2_bot.config import Settings
from hay_v2_bot.logging_utils import redact
from hay_v2_bot.pipelines.factory import SharedComponents, UserPipelines, build_user_pipelines

logger = logging.getLogger(__name__)

STATUS_MESSAGE = "Файл получен. Запускаю анализ и сохранение. Это может занять немного времени…"
DONE_MESSAGE = "Готово. Я изучил этот файл, теперь можем его обсудить."
SUMMARY_FALLBACK = "Не удалось составить резюме."
REPLY_FALLBACK = "Не смог сформулировать ответ."


@dataclass
class Reply:
    text: str
    photo_url: str | None = None


class BotService:
    def __init__(
        self,
        settings: Settings,
        shared: SharedComponents,
        memory_store: MemoryStore,
        pipelines_factory: Callable[[SharedComponents, MemoryStore, int], UserPipelines] = build_user_pipelines,
    ) -> None:
        self.settings = settings
        self.shared = shared
        self.memory_store = memory_store
        self.pipelines_factory = pipelines_factory
        self.user_pipelines: dict[int, UserPipelines] = {}

    def pipelines_for(self, user_id: int) -> UserPipelines:
        if user_id not in self.user_pipelines:
            logger.info("Building pipelines for user=%s", user_id)
            self.user_pipelines[user_id] = self.pipelines_factory(
                self.shared, self.memory_store, user_id
            )
            logger.info("Pipelines ready for user=%s", user_id)
        else:
            logger.debug("Reusing pipelines for user=%s", user_id)
        return self.user_pipelines[user_id]

    def handle_text(
        self,
        user_id: int,
        text: str,
        chat_id: int | None = None,
        username: str | None = None,
        first_name: str | None = None,
    ) -> Reply:
        started = time.monotonic()
        logger.info(
            "Incoming text: user=%s chat=%s username=%s text=%s",
            user_id,
            chat_id,
            username,
            redact(text),
        )
        pipelines = self.pipelines_for(user_id)
        messages = [*self.memory_store.recent_messages(user_id), ChatMessage.from_user(text)]
        logger.info(
            "Running generation pipeline: user=%s messages=%s",
            user_id,
            redact([message.text for message in messages]),
        )
        try:
            result = pipelines.generation.run(
                {
                    "text_embedder": {"text": text},
                    "memory_embedder": {"text": text},
                    "agent": {"messages": messages},
                    "memory_writer": {
                        "user_text": text,
                        "user_id": user_id,
                        "chat_id": chat_id,
                        "username": username,
                        "first_name": first_name,
                    },
                },
                include_outputs_from={"agent"},
            )
        except Exception:
            logger.exception(
                "Generation failed: user=%s chat=%s incoming_text=%s",
                user_id,
                chat_id,
                redact(text),
            )
            raise

        agent_result = result.get("agent", {})
        last_message = agent_result.get("last_message")
        reply = last_message.text.strip() if last_message and last_message.text else ""
        photo_url = agent_result.get("image_url")
        if not reply:
            logger.warning(
                "Agent returned empty reply: user=%s chat=%s last_message=%s",
                user_id,
                chat_id,
                redact(last_message),
            )
        logger.info(
            "Reply generated: user=%s chat=%s elapsed=%.2fs reply=%s photo_url=%s",
            user_id,
            chat_id,
            time.monotonic() - started,
            redact(reply),
            redact(photo_url),
        )
        return Reply(reply or REPLY_FALLBACK, photo_url)

    def handle_document(self, bot: Any, message: Any) -> bool:
        document = message.document
        filename = Path(document.file_name or "document").name
        chat_id = message.chat.id
        user_id = message.from_user.id
        started = time.monotonic()
        logger.info(
            "Incoming document: user=%s chat=%s filename=%s file_id=%s size=%s",
            user_id,
            chat_id,
            redact(filename),
            redact(document.file_id),
            document.file_size,
        )

        if document.file_size and document.file_size > self.settings.max_upload_bytes:
            logger.warning(
                "Document rejected: user=%s filename=%s size=%s limit=%s",
                user_id,
                redact(filename),
                document.file_size,
                self.settings.max_upload_bytes,
            )
            send_message(bot, chat_id, "Файл слишком большой. Лимит — 20 МБ.")
            return False

        send_message(bot, chat_id, STATUS_MESSAGE)
        path: Path | None = None
        doc_id: str | None = None
        summary: str | None = None
        try:
            file_info = bot.get_file(document.file_id)
            payload = bot.download_file(file_info.file_path)
            logger.info(
                "Document downloaded: user=%s filename=%s bytes=%d",
                user_id,
                redact(filename),
                len(payload),
            )
            suffix = Path(filename).suffix or ".pdf"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(payload)
                path = Path(tmp.name)

            pipelines = self.pipelines_for(user_id)
            doc_id = uuid.uuid4().hex
            logger.info(
                "Running ingestion pipeline: user=%s filename=%s doc_id=%s socket=%s",
                user_id,
                redact(filename),
                doc_id,
                pipelines.source_socket,
            )
            result = pipelines.ingestion.run(
                {
                    "converter": {pipelines.source_socket: [str(path)]},
                    "enricher": {
                        "filename": filename,
                        "user_id": user_id,
                        "doc_id": doc_id,
                    },
                },
                include_outputs_from={"enricher"},
            )
            summary = result.get("summarizer", {}).get("summary") or SUMMARY_FALLBACK
            chunks = result.get("writer", {}).get("documents_written", 0)
            enriched = result.get("enricher", {}).get("documents", [])
            extracted_chars = sum(len(item.content.strip()) for item in enriched)
            logger.info(
                "Document indexed: user=%s filename=%s doc_id=%s chunks=%s chars=%d elapsed=%.2fs summary=%s",
                user_id,
                redact(filename),
                doc_id,
                chunks,
                extracted_chars,
                time.monotonic() - started,
                redact(summary),
            )
            if extracted_chars == 0:
                logger.warning(
                    "Document produced no searchable text: user=%s filename=%s doc_id=%s",
                    user_id,
                    redact(filename),
                    doc_id,
                )
                send_message(
                    bot,
                    chat_id,
                    "Не удалось распознать текст в PDF. Возможно, файл содержит только изображения.",
                )
                return False
            send_message(bot, chat_id, DONE_MESSAGE)
            send_message(bot, chat_id, summary)
            return True
        except Exception:
            logger.exception(
                "Failed to process document: user=%s filename=%s doc_id=%s summary=%s",
                user_id,
                redact(filename),
                redact(doc_id),
                redact(summary),
            )
            send_message(bot, chat_id, "Не удалось обработать файл. Попробуйте другой документ.")
            return False
        finally:
            if path is not None:
                path.unlink(missing_ok=True)


def build_service(
    settings: Settings,
    ensure_index_fn: Callable[[Settings], None] = ensure_index,
) -> BotService:
    logger.info("Ensuring Pinecone index=%s", settings.index_name)
    ensure_index_fn(settings)
    logger.info("Pinecone index ready=%s", settings.index_name)
    logger.info("Configuring vision model=%s", settings.openai_model)
    configure_vision(settings)
    tools = build_tools(settings)
    logger.info("Tools ready: names=%s", redact([getattr(tool, "name", "tool") for tool in tools]))

    document_embedder = OpenAIDocumentEmbedder(
        api_key=Secret.from_token(settings.proxy_api_key),
        api_base_url=settings.proxy_base_url,
        model=settings.embedding_model,
        dimensions=settings.dimension,
        progress_bar=False,
    )
    text_embedder = OpenAITextEmbedder(
        api_key=Secret.from_token(settings.proxy_api_key),
        api_base_url=settings.proxy_base_url,
        model=settings.embedding_model,
        dimensions=settings.dimension,
    )
    summary_generator = OpenAIChatGenerator(
        api_key=Secret.from_token(settings.proxy_api_key),
        api_base_url=settings.proxy_base_url,
        model=settings.openai_model,
    )
    memory_store = MemoryStore(settings, document_embedder, text_embedder)
    logger.info("Memory store initialized: index=%s", settings.index_name)
    shared = SharedComponents(
        settings=settings,
        converter_factory=lambda: build_docling_converter(settings),
        document_embedder=document_embedder,
        summarizer=FileSummarizer(summary_generator),
        tools=tools,
    )
    return BotService(settings=settings, shared=shared, memory_store=memory_store)
