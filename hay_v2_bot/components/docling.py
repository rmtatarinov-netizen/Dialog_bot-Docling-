from __future__ import annotations

import logging
import os
from typing import Any

from hay_v2_bot.config import Settings

logger = logging.getLogger(__name__)


def _docling_haystack() -> tuple[Any, Any]:
    try:
        from docling_haystack.converter import DoclingConverter, ExportType
    except ImportError:
        from haystack_integrations.components.converters.docling import (
            DoclingConverter,
            ExportType,
        )
    return DoclingConverter, ExportType


def _tokenizer(settings: Settings) -> Any:
    try:
        import tiktoken
        from docling_core.transforms.chunker.tokenizer.openai import OpenAITokenizer
    except ImportError as exc:
        raise ImportError(
            "For OpenAI embeddings install 'docling-core[chunking-openai]' and 'tiktoken'"
        ) from exc

    return OpenAITokenizer(
        tokenizer=tiktoken.get_encoding("cl100k_base"),
        max_tokens=settings.max_chunk_tokens,
    )


def _pdf_pipeline_options() -> Any:
    from docling.datamodel.accelerator_options import AcceleratorOptions
    from docling.datamodel.pipeline_options import OcrAutoOptions, PdfPipelineOptions

    languages = [
        item.strip()
        for item in os.getenv("DOCLING_OCR_LANG", "").split(",")
        if item.strip()
    ]
    device = os.getenv("DOCLING_DEVICE", "cpu").strip() or "cpu"
    options = PdfPipelineOptions(
        do_ocr=True,
        ocr_options=OcrAutoOptions(lang=languages),
        accelerator_options=AcceleratorOptions(device=device),
    )
    if os.getenv("DOCLING_FORCE_OCR", "").strip().lower() in {"1", "true", "yes"}:
        from docling.datamodel.pipeline_options import OcrMode

        options.ocr_options.mode = OcrMode.FULL_PAGE
    return options


def _document_converter() -> Any:
    from docling.datamodel.base_models import InputFormat
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = _pdf_pipeline_options()
    logger.info(
        "Docling PDF pipeline: do_ocr=%s mode=%s lang=%s device=%s",
        options.do_ocr,
        getattr(options.ocr_options, "mode", "auto"),
        getattr(options.ocr_options, "lang", []),
        options.accelerator_options.device,
    )
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )


def build_docling_converter(settings: Settings) -> tuple[Any, str]:
    DoclingConverter, ExportType = _docling_haystack()
    from docling.chunking import HybridChunker

    logger.info(
        "Building Docling converter: export_type=%s max_chunk_tokens=%s",
        ExportType.DOC_CHUNKS,
        settings.max_chunk_tokens,
    )
    converter = DoclingConverter(
        converter=_document_converter(),
        export_type=ExportType.DOC_CHUNKS,
        chunker=HybridChunker(tokenizer=_tokenizer(settings)),
    )
    sockets = getattr(getattr(converter, "__haystack_input__", None), "_sockets_dict", {})
    source_socket = "sources" if "sources" in sockets else "paths"
    logger.info("Docling converter ready: source_socket=%s", source_socket)
    return converter, source_socket
