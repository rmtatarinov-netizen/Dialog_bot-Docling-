from __future__ import annotations

from haystack import Document, component
from haystack.dataclasses import ChatMessage

from hay_v2_bot.config import Settings
from hay_v2_bot.pipelines.generation import build_generation_pipeline
from hay_v2_bot.pipelines.ingestion import build_ingestion_pipeline


@component
class FakeConverter:
    @component.output_types(documents=list[Document])
    def run(self, sources: list[str]) -> dict:
        return {"documents": [Document(content="Чанк из файла", meta={"page_number": 7})]}


@component
class FakeEmbedder:
    @component.output_types(documents=list[Document])
    def run(self, documents: list[Document]) -> dict:
        return {"documents": documents}


@component
class FakeWriter:
    @component.output_types(documents_written=int)
    def run(self, documents: list[Document]) -> dict:
        return {"documents_written": len(documents)}


@component
class FakeSummarizer:
    @component.output_types(summary=str)
    def run(self, documents: list[Document]) -> dict:
        return {"summary": "Резюме документа."}


@component
class FakeQueryEmbedder:
    @component.output_types(embedding=list[float])
    def run(self, text: str) -> dict:
        return {"embedding": [0.1, 0.2]}


@component
class FakeRetriever:
    @component.output_types(documents=list[Document])
    def run(self, query_embedding: list[float]) -> dict:
        return {
            "documents": [
                Document(
                    content="Найденный чанк",
                    meta={"filename": "report.pdf", "page_number": 2, "timestamp": 1},
                )
            ]
        }


@component
class FakeAgent:
    @component.output_types(last_message=ChatMessage, image_url=str)
    def run(
        self,
        messages: list[ChatMessage],
        memory: str,
        document_context: str,
    ) -> dict:
        assert "report.pdf" in document_context
        assert memory
        return {
            "last_message": ChatMessage.from_assistant("Ответ"),
            "image_url": "",
        }


class RecordingMemoryStore:
    def __init__(self) -> None:
        self.saved: list[tuple[int, str, str]] = []
        self.histories: dict[int, list] = {}

    def remember(self, user_id: int, role: str, text: str, metadata=None) -> None:
        self.saved.append((user_id, role, text))

    def append_history(self, user_id: int, user_text: str, reply: str) -> None:
        self.histories[user_id] = [user_text, reply]

    def documents_retriever(self, user_id: int) -> FakeRetriever:
        return FakeRetriever()

    def memory_retriever(self, user_id: int) -> FakeRetriever:
        return FakeRetriever()


def test_ingestion_pipeline_runs_branches(settings, monkeypatch):
    pipe = build_ingestion_pipeline(
        converter=FakeConverter(),
        embedder=FakeEmbedder(),
        summarizer=FakeSummarizer(),
        document_store=FakeWriterStore(),
    )

    result = pipe.run(
        {
            "converter": {"sources": ["/tmp/report.pdf"]},
            "enricher": {"filename": "report.pdf", "user_id": 42, "doc_id": "doc-1"},
        },
        include_outputs_from={"enricher"},
    )

    assert result["writer"]["documents_written"] == 1
    assert result["summarizer"]["summary"] == "Резюме документа."
    assert result["enricher"]["documents"][0].meta["page_number"] == 7


class FakeWriterStore:
    def count_documents(self) -> int:
        return 0

    def write_documents(self, documents, policy=None) -> int:
        return len(documents)


def test_generation_pipeline_connects_retrievers_and_agent(monkeypatch, settings):
    monkeypatch.setattr(
        "hay_v2_bot.pipelines.generation.text_embedder", lambda settings: FakeQueryEmbedder()
    )
    monkeypatch.setattr(
        "hay_v2_bot.pipelines.generation.build_agent", lambda settings, tools: FakeAgent()
    )
    memory_store = RecordingMemoryStore()
    pipe = build_generation_pipeline(settings, [], memory_store, 42)

    result = pipe.run(
        {
            "text_embedder": {"text": "Что в файле?"},
            "memory_embedder": {"text": "Что в файле?"},
            "agent": {"messages": [ChatMessage.from_user("Что в файле?")]},
            "memory_writer": {"user_text": "Что в файле?", "user_id": 42},
        },
        include_outputs_from={"agent"},
    )

    assert result["agent"]["last_message"].text == "Ответ"
    assert result["memory_writer"]["written"] == 2
    assert len(memory_store.saved) == 2
