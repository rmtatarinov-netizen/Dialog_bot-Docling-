from __future__ import annotations

import logging
import time
from typing import Any

from haystack import Document, component

logger = logging.getLogger(__name__)


@component
class DocumentMetadataEnricher:
    @component.output_types(documents=list[Document])
    def run(
        self,
        documents: list[Document],
        filename: str,
        user_id: int,
        doc_id: str,
    ) -> dict[str, Any]:
        enriched: list[Document] = []
        for index, document in enumerate(documents):
            meta = dict(document.meta)
            page_number, headings = _provenance(meta.get("dl_meta"), meta)
            meta.update(
                {
                    "filename": filename,
                    "chunk_index": index,
                    "page_number": page_number,
                    "headings": headings,
                    "doc_id": doc_id,
                    "user_id": user_id,
                    "source": "docling",
                    "timestamp": int(time.time()),
                }
            )
            enriched.append(
                Document(id=f"{doc_id}:{index}", content=document.content, meta=meta)
            )

        total_chars = sum(len(document.content.strip()) for document in enriched)
        empty_chunks = sum(1 for document in enriched if not document.content.strip())
        if total_chars == 0:
            logger.warning(
                "No text extracted: user=%s filename=%s doc_id=%s chunks=%d",
                user_id,
                filename,
                doc_id,
                len(enriched),
            )
        else:
            logger.info(
                "Text extracted: user=%s filename=%s doc_id=%s chunks=%d chars=%d empty_chunks=%d",
                user_id,
                filename,
                doc_id,
                len(enriched),
                total_chars,
                empty_chunks,
            )
        return {"documents": enriched}


def _provenance(dl_meta: Any, meta: dict[str, Any]) -> tuple[int | None, list[str]]:
    if not dl_meta:
        return _plain_provenance(meta), _plain_headings(meta)
    try:
        from docling.chunking import DocChunk

        chunk = DocChunk.model_validate(dl_meta)
        page = None
        for item in chunk.meta.doc_items:
            for prov in item.prov:
                if prov.page_no is not None:
                    page = prov.page_no
                    break
            if page is not None:
                break
        return page, list(chunk.meta.headings or [])
    except Exception:
        return (
            _plain_provenance(meta) or _plain_provenance(dl_meta),
            _plain_headings(meta) or _plain_headings(dl_meta),
        )


def _plain_provenance(meta: Any) -> int | None:
    if not isinstance(meta, dict):
        return None
    for key in ("page_number", "page_no", "page"):
        value = meta.get(key)
        if isinstance(value, int):
            return value
    return None


def _plain_headings(meta: Any) -> list[str]:
    if not isinstance(meta, dict):
        return []
    headings = meta.get("headings")
    if isinstance(headings, list):
        return [str(item) for item in headings]
    return []
