from __future__ import annotations

from typing import Any

from haystack import Document, component

from hay_v2_bot.components.memory import format_memory


@component
class DocumentContextBuilder:
    def __init__(self, max_chars: int = 6000) -> None:
        self.max_chars = max_chars

    @component.output_types(document_context=str, sources=list[dict[str, Any]])
    def run(self, documents: list[Document]) -> dict[str, Any]:
        parts: list[str] = []
        sources: list[dict[str, Any]] = []
        used = 0

        for document in documents:
            meta = document.meta
            label = f"[{len(parts) + 1}] {meta.get('filename', 'документ')}"
            if meta.get("page_number"):
                label += f", стр. {meta['page_number']}"
            headings = meta.get("headings") or []
            if headings:
                label += f", раздел: {' / '.join(str(item) for item in headings)}"

            text = " ".join(document.content.split())
            chunk = f"{label}: {text}"
            if used + len(chunk) > self.max_chars:
                break
            parts.append(chunk)
            used += len(chunk) + 1
            sources.append(
                {
                    "filename": meta.get("filename"),
                    "page_number": meta.get("page_number"),
                    "chunk_index": meta.get("chunk_index"),
                    "doc_id": meta.get("doc_id"),
                }
            )

        context = "\n".join(parts) if parts else "Нет данных из документов."
        return {"document_context": context, "sources": sources}


@component
class MemoryContextBuilder:
    def __init__(self, max_fact_length: int = 500) -> None:
        self.max_fact_length = max_fact_length

    @component.output_types(memory=str)
    def run(self, documents: list[Document]) -> dict[str, str]:
        memory = format_memory(documents, self.max_fact_length)
        return {"memory": memory or "Нет данных."}
