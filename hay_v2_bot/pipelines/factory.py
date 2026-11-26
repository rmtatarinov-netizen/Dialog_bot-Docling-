from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from haystack import Pipeline
from haystack.components.embedders import OpenAIDocumentEmbedder
from haystack.tools import Tool

from hay_v2_bot.components.memory import MemoryStore
from hay_v2_bot.components.summarizer import FileSummarizer
from hay_v2_bot.config import Settings
from hay_v2_bot.pipelines.generation import build_generation_pipeline
from hay_v2_bot.pipelines.ingestion import build_ingestion_pipeline

ConverterFactory = Callable[[], tuple[Any, str]]


@dataclass
class SharedComponents:
    settings: Settings
    converter_factory: ConverterFactory
    document_embedder: OpenAIDocumentEmbedder
    summarizer: FileSummarizer
    tools: list[Tool]


@dataclass
class UserPipelines:
    ingestion: Pipeline
    generation: Pipeline
    source_socket: str


def build_user_pipelines(
    shared: SharedComponents,
    memory_store: MemoryStore,
    user_id: int,
) -> UserPipelines:
    converter, source_socket = shared.converter_factory()
    ingestion = build_ingestion_pipeline(
        converter=converter,
        embedder=shared.document_embedder,
        summarizer=shared.summarizer,
        document_store=memory_store.documents_store(user_id),
    )
    generation = build_generation_pipeline(
        settings=shared.settings,
        tools=shared.tools,
        memory_store=memory_store,
        user_id=user_id,
    )
    return UserPipelines(
        ingestion=ingestion,
        generation=generation,
        source_socket=source_socket,
    )
