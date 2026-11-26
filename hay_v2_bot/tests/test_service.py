from __future__ import annotations

from haystack import Document
from haystack.dataclasses import ChatMessage

import hay_v2_bot.bot.service as service_module
from conftest import FakeBot, make_message
from hay_v2_bot.bot.service import (
    DONE_MESSAGE,
    STATUS_MESSAGE,
    REPLY_FALLBACK,
    BotService,
)


def test_handle_text_uses_pipeline_and_returns_reply_and_photo(service_factory):
    generation_result = {
        "agent": {
            "last_message": ChatMessage.from_assistant("  Ответ по документу.  "),
            "image_url": "https://example.com/cat.jpg",
        }
    }
    service, pipelines, _ = service_factory(generation_result=generation_result)

    reply = service.handle_text(
        42, "О чём файл?", chat_id=7, username="tester", first_name="Test"
    )

    assert reply.text == "Ответ по документу."
    assert reply.photo_url == "https://example.com/cat.jpg"
    call = pipelines.generation.calls[0]
    assert call["text_embedder"]["text"] == "О чём файл?"
    assert call["memory_embedder"]["text"] == "О чём файл?"
    assert call["agent"]["messages"][-1].text == "О чём файл?"
    assert call["memory_writer"]["user_text"] == "О чём файл?"
    assert call["memory_writer"]["user_id"] == 42
    assert pipelines.generation.kwargs[0]["include_outputs_from"] == {"agent"}


def test_handle_text_falls_back_for_empty_reply(service_factory):
    service, _, _ = service_factory(
        generation_result={"agent": {"last_message": ChatMessage.from_assistant("   ")}}
    )

    assert service.handle_text(42, "Привет").text == REPLY_FALLBACK


def test_handle_document_sends_status_done_and_one_sentence_summary(service_factory):
    ingestion_result = {
        "writer": {"documents_written": 3},
        "summarizer": {"summary": "Документ о физике."},
        "enricher": {"documents": [Document(content="Текст из PDF")]},
    }
    service, pipelines, _ = service_factory(ingestion_result=ingestion_result)
    bot = FakeBot()

    assert service.handle_document(bot, make_message()) is True

    assert bot.messages[0][1] == STATUS_MESSAGE
    assert bot.messages[1][1] == DONE_MESSAGE
    assert bot.messages[2][1] == "Документ о физике."
    call = pipelines.ingestion.calls[0]
    assert str(call["converter"]["sources"][0]).endswith(".pdf")
    assert call["enricher"]["filename"] == "report.pdf"
    assert call["enricher"]["user_id"] == 42
    assert call["enricher"]["doc_id"]
    assert pipelines.ingestion.kwargs[0]["include_outputs_from"] == {"enricher"}


def test_handle_document_reports_empty_extracted_text(service_factory):
    ingestion_result = {
        "writer": {"documents_written": 0},
        "summarizer": {"summary": "Пустой документ."},
        "enricher": {"documents": [Document(content="   ")]},
    }
    service, _, _ = service_factory(ingestion_result=ingestion_result)
    bot = FakeBot()

    assert service.handle_document(bot, make_message()) is False

    assert bot.messages[0][1] == STATUS_MESSAGE
    assert bot.messages[-1][1].startswith("Не удалось распознать текст")
    assert DONE_MESSAGE not in [text for _, text in bot.messages]


def test_handle_document_rejects_large_file(service_factory):
    service, pipelines, _ = service_factory()
    bot = FakeBot()

    assert service.handle_document(bot, make_message(file_size=21 * 1024 * 1024)) is False

    assert pipelines.ingestion.calls == []
    assert "слишком большой" in bot.messages[0][1]


def test_handle_document_reports_ingestion_failure(service_factory):
    class BrokenPipeline:
        def run(self, data):
            raise RuntimeError("docling failed")

    service, pipelines, _ = service_factory()
    pipelines.ingestion = BrokenPipeline()
    bot = FakeBot()

    assert service.handle_document(bot, make_message()) is False

    assert bot.messages[-1][1].startswith("Не удалось обработать файл")


def test_build_service_creates_text_embedder(monkeypatch, settings):
    class FakeEmbedder:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

    class FakeMemoryStore:
        def __init__(self, settings, document_embedder, text_embedder) -> None:
            self.document_embedder = document_embedder
            self.text_embedder = text_embedder

    monkeypatch.setattr(service_module, "OpenAIDocumentEmbedder", FakeEmbedder)
    monkeypatch.setattr(service_module, "OpenAITextEmbedder", FakeEmbedder)
    monkeypatch.setattr(service_module, "OpenAIChatGenerator", FakeEmbedder)
    monkeypatch.setattr(service_module, "MemoryStore", FakeMemoryStore)
    monkeypatch.setattr(service_module, "configure_vision", lambda settings: None)
    monkeypatch.setattr(service_module, "build_tools", lambda settings: [])

    service = service_module.build_service(
        settings=settings, ensure_index_fn=lambda settings: None
    )

    assert isinstance(service, BotService)
    assert isinstance(service.memory_store.text_embedder, FakeEmbedder)
