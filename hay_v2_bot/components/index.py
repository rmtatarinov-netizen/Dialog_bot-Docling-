from __future__ import annotations

import logging
import time

import pinecone

from hay_v2_bot.config import Settings

logger = logging.getLogger(__name__)


def ensure_index(settings: Settings) -> None:
    logger.info(
        "Connecting to Pinecone: index=%s dimension=%s metric=%s cloud=%s region=%s",
        settings.index_name,
        settings.dimension,
        settings.metric,
        settings.cloud,
        settings.region,
    )
    client = pinecone.Pinecone(api_key=settings.pinecone_api_key)
    existing = client.list_indexes().names()
    if settings.index_name not in existing:
        logger.info("Creating Pinecone index=%s", settings.index_name)
        client.create_index(
            name=settings.index_name,
            dimension=settings.dimension,
            metric=settings.metric,
            spec=pinecone.ServerlessSpec(cloud=settings.cloud, region=settings.region),
        )
    else:
        logger.info("Pinecone index already exists=%s", settings.index_name)

    deadline = time.monotonic() + settings.index_ready_timeout
    wait_logged = False
    while True:
        description = client.describe_index(settings.index_name)
        if isinstance(description, dict):
            ready = (description.get("status") or {}).get("ready", False)
        else:
            ready = getattr(getattr(description, "status", None), "ready", False)
        if ready:
            logger.info("Pinecone index ready=%s", settings.index_name)
            return
        if not wait_logged:
            logger.info("Waiting for Pinecone index=%s", settings.index_name)
            wait_logged = True
        if time.monotonic() >= deadline:
            logger.error("Pinecone index timeout=%s", settings.index_name)
            raise TimeoutError(f"Index {settings.index_name!r} was not ready in time")
        time.sleep(1)
