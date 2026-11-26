from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    telegram_token: str
    pinecone_api_key: str
    proxy_api_key: str
    proxy_base_url: str
    openai_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    dimension: int = 1536
    metric: str = "cosine"
    cloud: str = "aws"
    region: str = "us-east-1"
    index_name: str = "haystack-memory"
    index_ready_timeout: int = 60
    memory_top_k: int = 5
    docs_top_k: int = 3
    history_limit: int = 10
    max_fact_length: int = 500
    max_agent_steps: int = 5
    max_chunk_tokens: int = 8191
    max_upload_bytes: int = 20 * 1024 * 1024
    serper_api_key: str | None = None
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        load_dotenv(dotenv_path=Path(__file__).resolve().parents[1] / ".env")

        required = ("TELEGRAM_BOT_TOKEN", "PINECONE_API_KEY", "PROXYAPI_API_KEY", "PROXYAPI_BASE_URL")
        missing = [name for name in required if not os.getenv(name)]
        if missing:
            raise ValueError("Missing required environment variables: " + ", ".join(missing))

        metric = os.getenv("PINECONE_METRIC", "cosine")
        if metric != "cosine":
            raise ValueError("Pinecone index must use cosine metric")

        return cls(
            telegram_token=os.environ["TELEGRAM_BOT_TOKEN"],
            pinecone_api_key=os.environ["PINECONE_API_KEY"],
            proxy_api_key=os.environ["PROXYAPI_API_KEY"],
            proxy_base_url=os.environ["PROXYAPI_BASE_URL"],
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            dimension=int(os.getenv("PINECONE_DIMENSION", "1536")),
            metric=metric,
            cloud=os.getenv("PINECONE_CLOUD", "aws"),
            region=os.getenv("PINECONE_REGION", "us-east-1"),
            index_name=os.getenv("PINECONE_HAYSTACK_INDEX_NAME", "haystack-memory"),
            index_ready_timeout=int(os.getenv("PINECONE_INDEX_READY_TIMEOUT", "60")),
            serper_api_key=os.getenv("SERPERDEV_API_KEY") or None,
        )
