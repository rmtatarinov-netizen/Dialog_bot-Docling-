from __future__ import annotations

import logging
import re

from haystack import Document, component
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage

from hay_v2_bot.logging_utils import redact

logger = logging.getLogger(__name__)

SUMMARY_PROMPT = (
    "Составь ровно одно короткое предложение на русском языке, которое кратко пересказывает "
    "содержимое документа. Без списков, без заголовков, без переносов строк, без пояснений. "
    "Верни только это предложение."
)


@component
class FileSummarizer:
    def __init__(self, generator: OpenAIChatGenerator, max_chars: int = 8000) -> None:
        self.generator = generator
        self.max_chars = max_chars

    @component.output_types(summary=str)
    def run(self, documents: list[Document]) -> dict[str, str]:
        text = "\n".join(document.content for document in documents[:30])[: self.max_chars]
        result = self.generator.run(
            [ChatMessage.from_user(f"{SUMMARY_PROMPT}\n\n{text}")]
        )
        raw = result["replies"][0].text if result.get("replies") else ""
        summary = one_sentence(raw)
        logger.info("Summary generated: documents=%d chars=%d summary=%s", len(documents), len(text), redact(summary))
        return {"summary": summary}


def one_sentence(text: str | None) -> str:
    normalized = " ".join((text or "").split())
    if not normalized:
        return "Не удалось составить резюме."

    match = re.match(r"^.+?[.!?](?=\s|$)", normalized)
    sentence = match.group(0) if match else normalized
    sentence = sentence.strip()
    if sentence[-1] not in ".!?":
        sentence += "."
    return sentence
