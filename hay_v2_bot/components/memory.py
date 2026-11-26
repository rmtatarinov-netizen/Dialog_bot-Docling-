from __future__ import annotations

import logging
import time
import uuid
from collections import defaultdict, deque
from typing import Any

from haystack import Document
from haystack.components.embedders import OpenAIDocumentEmbedder, OpenAITextEmbedder
from haystack.dataclasses import ChatMessage
from haystack.document_stores.types import DuplicatePolicy
from haystack_integrations.components.retrievers.pinecone import PineconeEmbeddingRetriever
from haystack_integrations.document_stores.pinecone import PineconeDocumentStore

from hay_v2_bot.config import Settings
from hay_v2_bot.logging_utils import redact

logger = logging.getLogger(__name__)


class MemoryStore:
    def __init__(
        self,
        settings: Settings,
        document_embedder: OpenAIDocumentEmbedder,
        text_embedder: OpenAITextEmbedder,
    ) -> None:
        self.settings = settings
        self.document_embedder = document_embedder
        self.text_embedder = text_embedder
        self.stores: dict[str, PineconeDocumentStore] = {}
        self.retrievers: dict[str, PineconeEmbeddingRetriever] = {}
        self.histories: dict[int, deque[dict[str, str]]] = defaultdict(
            lambda: deque(maxlen=settings.history_limit)
        )

    def _store(self, namespace: str, top_k: int) -> PineconeDocumentStore:
        if namespace not in self.stores:
            logger.info(
                "Creating Pinecone store: index=%s namespace=%s top_k=%s",
                self.settings.index_name,
                namespace,
                top_k,
            )
            self.stores[namespace] = PineconeDocumentStore(
                index=self.settings.index_name,
                namespace=namespace,
                dimension=self.settings.dimension,
                metric=self.settings.metric,
                spec={"serverless": {"cloud": self.settings.cloud, "region": self.settings.region}},
                show_progress=False,
            )
            self.retrievers[namespace] = PineconeEmbeddingRetriever(
                document_store=self.stores[namespace], top_k=top_k
            )
        return self.stores[namespace]

    def memory_store(self, user_id: int) -> PineconeDocumentStore:
        return self._store(f"user_{user_id}", self.settings.memory_top_k)

    def documents_store(self, user_id: int) -> PineconeDocumentStore:
        return self._store(f"docs_{user_id}", self.settings.docs_top_k)

    def memory_retriever(self, user_id: int) -> PineconeEmbeddingRetriever:
        self.memory_store(user_id)
        return self.retrievers[f"user_{user_id}"]

    def documents_retriever(self, user_id: int) -> PineconeEmbeddingRetriever:
        self.documents_store(user_id)
        return self.retrievers[f"docs_{user_id}"]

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
        self.memory_store(user_id).write_documents([embedded], policy=DuplicatePolicy.OVERWRITE)
        logger.info(
            "Memory written: user=%s role=%s text=%s",
            user_id,
            role,
            redact(text),
        )

    def recall(self, user_id: int, query: str) -> str:
        embedding = self.text_embedder.run(query)["embedding"]
        documents = self.memory_retriever(user_id).run(query_embedding=embedding)["documents"]
        memory = format_memory(documents, self.settings.max_fact_length)
        logger.info(
            "Memory recalled: user=%s query=%s count=%d context=%s",
            user_id,
            redact(query),
            len(documents),
            redact(memory),
        )
        return memory

    def recent_messages(self, user_id: int) -> list[ChatMessage]:
        return [
            message
            for turn in self.histories[user_id]
            for message in (
                ChatMessage.from_user(turn["user"]),
                ChatMessage.from_assistant(turn["assistant"]),
            )
        ]

    def append_history(self, user_id: int, user_text: str, reply: str) -> None:
        self.histories[user_id].append({"user": user_text, "assistant": reply})


def format_memory(documents: list[Document], max_fact_length: int) -> str:
    lines: list[str] = []
    for document in sorted(documents, key=lambda item: item.meta.get("timestamp", 0), reverse=True):
        fact = " ".join(document.content.split())
        if not fact:
            continue
        if len(fact) > max_fact_length:
            fact = fact[:max_fact_length] + "…"
        role = document.meta.get("role", "сообщение")
        line = f"- [{role}] {fact}"
        if line not in lines:
            lines.append(line)
    return "\n".join(lines)
