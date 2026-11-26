from __future__ import annotations

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import OcrMode
from haystack import Document
from haystack.components.agents import Agent
from haystack.dataclasses import ChatMessage

from hay_v2_bot.components.agent import build_agent
from hay_v2_bot.components.context_builder import (
    DocumentContextBuilder,
    MemoryContextBuilder,
)
from hay_v2_bot.components.docling import _document_converter, _pdf_pipeline_options
from hay_v2_bot.components.enricher import DocumentMetadataEnricher
from hay_v2_bot.components.summarizer import FileSummarizer, one_sentence


class FakeGenerator:
    def __init__(self, text: str) -> None:
        self.text = text
        self.prompts: list[str] = []

    def run(self, messages: list[ChatMessage]) -> dict:
        self.prompts.append(messages[0].text)
        return {"replies": [ChatMessage.from_assistant(self.text)]}


def test_build_agent_accepts_prompt_variables(settings):
    agent = build_agent(settings, [])

    assert isinstance(agent, Agent)
    assert "image_url" in agent.state_schema
    assert "memory" not in agent.state_schema
    assert "document_context" not in agent.state_schema


def test_enricher_adds_required_metadata():
    document = Document(content="Текст", meta={"dl_meta": {"page_no": 4, "headings": ["Глава"]}})

    result = DocumentMetadataEnricher().run(
        documents=[document], filename="report.pdf", user_id=42, doc_id="doc-1"
    )

    meta = result["documents"][0].meta
    assert meta["filename"] == "report.pdf"
    assert meta["chunk_index"] == 0
    assert meta["page_number"] == 4
    assert meta["headings"] == ["Глава"]
    assert meta["user_id"] == 42
    assert meta["doc_id"] == "doc-1"
    assert meta["source"] == "docling"
    assert "timestamp" in meta


def test_docling_pdf_options_enable_ocr_and_force_mode(monkeypatch):
    monkeypatch.delenv("DOCLING_DEVICE", raising=False)
    monkeypatch.setenv("DOCLING_OCR_LANG", "rus,eng")
    monkeypatch.setenv("DOCLING_FORCE_OCR", "1")

    options = _pdf_pipeline_options()

    assert options.do_ocr is True
    assert options.ocr_options.lang == ["rus", "eng"]
    assert options.ocr_options.mode == OcrMode.FULL_PAGE
    assert options.accelerator_options.device == "cpu"


def test_docling_pdf_options_allow_device_override(monkeypatch):
    monkeypatch.setenv("DOCLING_DEVICE", "cuda:0")

    options = _pdf_pipeline_options()

    assert options.accelerator_options.device == "cuda:0"


def test_document_converter_sets_pdf_pipeline_options(monkeypatch):
    class FakeDocumentConverter:
        def __init__(self, format_options):
            self.format_options = format_options

    monkeypatch.setattr("docling.document_converter.DocumentConverter", FakeDocumentConverter)
    monkeypatch.delenv("DOCLING_DEVICE", raising=False)
    monkeypatch.delenv("DOCLING_FORCE_OCR", raising=False)

    converter = _document_converter()

    pdf_options = converter.format_options[InputFormat.PDF].pipeline_options
    assert pdf_options.do_ocr is True
    assert pdf_options.ocr_options.mode == OcrMode.DEFAULT
    assert pdf_options.accelerator_options.device == "cpu"


def test_one_sentence_keeps_only_first_sentence():
    assert one_sentence("Первое предложение. Второе предложение! Третье?") == "Первое предложение."
    assert one_sentence("  без точки  ") == "без точки."
    assert one_sentence("") == "Не удалось составить резюме."


def test_summarizer_uses_llm_and_normalizes_answer():
    generator = FakeGenerator("Кратко о документе. И ещё одно предложение.")
    summarizer = FileSummarizer(generator)

    result = summarizer.run(documents=[Document(content="Содержимое файла")])

    assert result["summary"] == "Кратко о документе."
    assert "Содержимое файла" in generator.prompts[0]


def test_context_builder_formats_documents_and_memory():
    document = Document(
        content="  Текст чанка  ",
        meta={"filename": "a.pdf", "page_number": 3, "chunk_index": 1, "doc_id": "d1"},
    )
    context = DocumentContextBuilder().run([document])["document_context"]

    assert "[1] a.pdf, стр. 3" in context
    assert "Текст чанка" in context

    memory = MemoryContextBuilder().run([])["memory"]
    assert memory == "Нет данных."
