from __future__ import annotations

from haystack import Pipeline
from haystack.components.embedders import OpenAITextEmbedder
from haystack.utils import Secret

from hay_v2_bot.components.agent import build_agent
from hay_v2_bot.components.context_builder import (
    DocumentContextBuilder,
    MemoryContextBuilder,
)
from hay_v2_bot.components.memory import MemoryStore
from hay_v2_bot.components.memory_writer import MemoryWriter
from hay_v2_bot.config import Settings


def text_embedder(settings: Settings) -> OpenAITextEmbedder:
    return OpenAITextEmbedder(
        api_key=Secret.from_token(settings.proxy_api_key),
        api_base_url=settings.proxy_base_url,
        model=settings.embedding_model,
        dimensions=settings.dimension,
    )


def build_generation_pipeline(
    settings: Settings,
    tools: list,
    memory_store: MemoryStore,
    user_id: int,
) -> Pipeline:
    pipe = Pipeline()
    pipe.add_component("text_embedder", text_embedder(settings))
    pipe.add_component("retriever", memory_store.documents_retriever(user_id))
    pipe.add_component("context_builder", DocumentContextBuilder())

    pipe.add_component("memory_embedder", text_embedder(settings))
    pipe.add_component("memory_retriever", memory_store.memory_retriever(user_id))
    pipe.add_component("memory_context_builder", MemoryContextBuilder(settings.max_fact_length))

    pipe.add_component("agent", build_agent(settings, tools))
    pipe.add_component("memory_writer", MemoryWriter(memory_store))

    pipe.connect("text_embedder.embedding", "retriever.query_embedding")
    pipe.connect("retriever.documents", "context_builder.documents")
    pipe.connect("context_builder.document_context", "agent.document_context")

    pipe.connect("memory_embedder.embedding", "memory_retriever.query_embedding")
    pipe.connect("memory_retriever.documents", "memory_context_builder.documents")
    pipe.connect("memory_context_builder.memory", "agent.memory")

    pipe.connect("agent.last_message", "memory_writer.last_message")
    return pipe
