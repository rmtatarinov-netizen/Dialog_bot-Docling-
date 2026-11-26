from __future__ import annotations

import logging
import os
import time
import uuid
from collections import defaultdict, deque
from typing import Any

import pinecone
from dotenv import load_dotenv
from haystack import Document
from haystack.components.agents import Agent
from haystack.components.embedders import OpenAIDocumentEmbedder, OpenAITextEmbedder
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage
from haystack.document_stores.types import DuplicatePolicy
from haystack.tools import Tool
from haystack.utils import Secret
from haystack_integrations.components.retrievers.pinecone import PineconeEmbeddingRetriever
from haystack_integrations.document_stores.pinecone import PineconeDocumentStore

from agent_tools import build_tools
from hay_v2_bot.logging_utils import redact

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_INDEX = "haystack-memory"
DEFAULT_DIMENSION = 1536
MEMORY_TOP_K = 5
HISTORY_LIMIT = 10
MAX_FACT_LENGTH = 500
INDEX_READY_TIMEOUT = 60

SYSTEM_PROMPT = """
Ты умный личный помощник в Telegram. Отвечай на языке собеседника, по умолчанию по-русски.
Веди себя как реальный помощник: помни предыдущие реплики, учитывай контекст, уточняй,
если информации не хватает, и не выдумывай факты о пользователе.

Долговременный контекст о пользователе:
{{memory}}

Используй этот контекст в ответе. Если контекст пуст, просто продолжай диалог.
Когда пользователь просит факт или картинку про собаку или кошку, используй соответствующий инструмент.
Картинку, полученную инструментом, обязательно описывает сама модель OpenAI: породу и краткую историю.
Для вопросов о текущих событиях используй web_search, если он доступен.
"""


class PersonalAssistant:
    def __init__(self) -> None:
        load_dotenv()
        self.api_key = os.getenv("PROXYAPI_API_KEY")
        self.base_url = os.getenv("PROXYAPI_BASE_URL")
        if not self.api_key or not self.base_url:
            raise ValueError("PROXYAPI_API_KEY and PROXYAPI_BASE_URL must be set")

        self.index_name = os.getenv("PINECONE_HAYSTACK_INDEX_NAME", DEFAULT_INDEX)
        self.dimension = int(os.getenv("PINECONE_DIMENSION", str(DEFAULT_DIMENSION)))
        self.metric = os.getenv("PINECONE_METRIC", "cosine")
        if self.metric != "cosine":
            raise ValueError("Pinecone index must use cosine metric")
        self.cloud = os.getenv("PINECONE_CLOUD", "aws")
        self.region = os.getenv("PINECONE_REGION", "us-east-1")

        logger.info("Checking Pinecone index=%s", self.index_name)
        self._ensure_index()
        logger.info("Pinecone index ready: index=%s", self.index_name)

        logger.info("Building tools")
        tools: list[Tool] = build_tools()
        self.agent = Agent(
            chat_generator=OpenAIChatGenerator(
                api_key=Secret.from_env_var("PROXYAPI_API_KEY"),
                api_base_url=self.base_url,
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            ),
            tools=tools,
            system_prompt=SYSTEM_PROMPT,
            state_schema={"image_url": {"type": str}},
            max_agent_steps=5,
            raise_on_tool_invocation_failure=False,
        )
        self.document_embedder = OpenAIDocumentEmbedder(
            api_key=Secret.from_env_var("PROXYAPI_API_KEY"),
            api_base_url=self.base_url,
            model=EMBEDDING_MODEL,
            dimensions=self.dimension,
            progress_bar=False,
        )
        self.text_embedder = OpenAITextEmbedder(
            api_key=Secret.from_env_var("PROXYAPI_API_KEY"),
            api_base_url=self.base_url,
            model=EMBEDDING_MODEL,
            dimensions=self.dimension,
        )
        self.stores: dict[str, PineconeDocumentStore] = {}
        self.retrievers: dict[str, PineconeEmbeddingRetriever] = {}
        self.histories: dict[int, deque[dict[str, str]]] = defaultdict(
            lambda: deque(maxlen=HISTORY_LIMIT)
        )
        logger.info(
            "Haystack assistant ready: index=%s dimension=%s tools=%s",
            self.index_name,
            self.dimension,
            [tool.name for tool in tools],
        )

    def _ensure_index(self) -> None:
        api_key = os.getenv("PINECONE_API_KEY")
        if not api_key:
            raise ValueError("PINECONE_API_KEY is not set")

        client = pinecone.Pinecone(api_key=api_key)
        if self.index_name not in client.list_indexes().names():
            logger.info("Creating Pinecone index=%s", self.index_name)
            client.create_index(
                name=self.index_name,
                dimension=self.dimension,
                metric=self.metric,
                spec=pinecone.ServerlessSpec(cloud=self.cloud, region=self.region),
            )

        deadline = time.monotonic() + float(
            os.getenv("PINECONE_INDEX_READY_TIMEOUT", str(INDEX_READY_TIMEOUT))
        )
        while True:
            description = client.describe_index(self.index_name)
            if isinstance(description, dict):
                ready = (description.get("status") or {}).get("ready", False)
            else:
                ready = getattr(getattr(description, "status", None), "ready", False)
            if ready:
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Index {self.index_name!r} was not ready in time")
            time.sleep(1)

    def _store(self, user_id: int) -> PineconeDocumentStore:
        namespace = f"user_{user_id}"
        if namespace not in self.stores:
            store = PineconeDocumentStore(
                index=self.index_name,
                namespace=namespace,
                dimension=self.dimension,
                metric=self.metric,
                spec={"serverless": {"cloud": self.cloud, "region": self.region}},
                show_progress=False,
            )
            self.stores[namespace] = store
            self.retrievers[namespace] = PineconeEmbeddingRetriever(
                document_store=store, top_k=MEMORY_TOP_K
            )
        return self.stores[namespace]

    def remember(
        self,
        user_id: int,
        role: str,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        meta: dict[str, Any] = {
            "user_id": user_id,
            "role": role,
            "source": "telegram",
            "timestamp": int(time.time()),
        }
        for key, value in (metadata or {}).items():
            if value is not None:
                meta[key] = value

        document = Document(
            id=f"{user_id}:{int(time.time() * 1000)}:{uuid.uuid4().hex[:8]}",
            content=text,
            meta=meta,
        )
        embedded = self.document_embedder.run([document])["documents"][0]
        written = self._store(user_id).write_documents([embedded], policy=DuplicatePolicy.OVERWRITE)
        logger.info(
            "Remembered %s message for user=%s: %d vector(s) text=%s",
            role,
            user_id,
            written,
            redact(text),
        )

    def recall(self, user_id: int, query: str) -> str:
        embedding = self.text_embedder.run(query)["embedding"]
        retriever = self.retrievers.get(f"user_{user_id}")
        if retriever is None:
            self._store(user_id)
            retriever = self.retrievers[f"user_{user_id}"]
        documents = retriever.run(query_embedding=embedding)["documents"]

        lines: list[str] = []
        for document in sorted(
            documents, key=lambda item: item.meta.get("timestamp", 0), reverse=True
        ):
            fact = " ".join(document.content.split())
            if not fact:
                continue
            if len(fact) > MAX_FACT_LENGTH:
                fact = fact[:MAX_FACT_LENGTH] + "…"
            role = document.meta.get("role", "сообщение")
            line = f"- [{role}] {fact}"
            if line not in lines:
                lines.append(line)
        memory = "\n".join(lines)
        logger.info(
            "Recalled %d memories for user=%s query=%s context=%s",
            len(lines),
            user_id,
            redact(query),
            redact(memory),
        )
        return memory

    def recent_messages(self, user_id: int) -> list[ChatMessage]:
        messages: list[ChatMessage] = []
        for turn in self.histories[user_id]:
            messages.append(ChatMessage.from_user(turn["user"]))
            messages.append(ChatMessage.from_assistant(turn["assistant"]))
        return messages

    def handle(
        self,
        user_id: int,
        text: str,
        chat_id: int | None = None,
        username: str | None = None,
        first_name: str | None = None,
    ) -> tuple[str, str | None]:
        memory_context = self.recall(user_id, text)
        messages = [*self.recent_messages(user_id), ChatMessage.from_user(text)]

        logger.info(
            "Running agent: user=%s messages=%s memory=%s",
            user_id,
            redact([message.text for message in messages]),
            redact(memory_context),
        )
        result = self.agent.run(messages=messages, memory=memory_context or "Нет данных.")
        final_message = result["last_message"]
        reply = final_message.text.strip() if final_message.text else ""
        if not reply:
            reply = "Не смог сформулировать ответ."
        photo_url = result.get("image_url") or None

        metadata = {"chat_id": chat_id, "username": username, "first_name": first_name}
        self.remember(user_id, "user", text, metadata)
        self.remember(user_id, "assistant", reply)
        self.histories[user_id].append({"user": text, "assistant": reply})
        logger.info(
            "Reply generated: user=%s length=%d photo=%s reply=%s",
            user_id,
            len(reply),
            bool(photo_url),
            redact(reply),
        )
        return reply, photo_url
