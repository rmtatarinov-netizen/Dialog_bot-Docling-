from __future__ import annotations

from haystack import Pipeline
from haystack.components.writers import DocumentWriter

from hay_v2_bot.components.enricher import DocumentMetadataEnricher
from hay_v2_bot.components.summarizer import FileSummarizer


def build_ingestion_pipeline(
    converter,
    embedder,
    summarizer: FileSummarizer,
    document_store,
) -> Pipeline:
    pipe = Pipeline()
    pipe.add_component("converter", converter)
    pipe.add_component("enricher", DocumentMetadataEnricher())
    pipe.add_component("embedder", embedder)
    pipe.add_component("writer", DocumentWriter(document_store=document_store))
    pipe.add_component("summarizer", summarizer)

    pipe.connect("converter.documents", "enricher.documents")
    pipe.connect("enricher.documents", "embedder.documents")
    pipe.connect("embedder.documents", "writer.documents")
    pipe.connect("enricher.documents", "summarizer.documents")
    return pipe
