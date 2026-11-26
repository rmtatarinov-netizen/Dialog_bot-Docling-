from __future__ import annotations

from types import SimpleNamespace

import pytest
from haystack.dataclasses import ChatMessage

from hay_v2_bot.bot.service import BotService
from hay_v2_bot.config import Settings


@pytest.fixture
def settings() -> Settings:
    return Settings(
        telegram_token="telegram-token",
        pinecone_api_key="pinecone-key",
        proxy_api_key="proxy-key",
        proxy_base_url="https://api.example",
    )


class FakePipeline:
    def __init__(self, result: dict | None = None) -> None:
        self.result = result or {}
        self.calls: list[dict] = []
        self.kwargs: list[dict] = []

    def run(self, data: dict, **kwargs) -> dict:
        self.calls.append(data)
        self.kwargs.append(kwargs)
        return self.result


class FakeUserPipelines:
    def __init__(self, ingestion_result: dict | None = None, generation_result: dict | None = None) -> None:
        self.ingestion = FakePipeline(ingestion_result)
        self.generation = FakePipeline(generation_result)
        self.source_socket = "sources"


class FakeMemoryStore:
    def __init__(self) -> None:
        self.histories: dict[int, list] = {}

    def recent_messages(self, user_id: int) -> list[ChatMessage]:
        return list(self.histories.get(user_id, []))


class FakeBot:
    def __init__(self, payload: bytes = b"%PDF-1.4 test") -> None:
        self.payload = payload
        self.messages: list[tuple[int, str]] = []
        self.photos: list[tuple[int, str]] = []

    def send_message(self, chat_id: int, text: str) -> None:
        self.messages.append((chat_id, text))

    def send_photo(self, chat_id: int, url: str) -> None:
        self.photos.append((chat_id, url))

    def get_file(self, file_id: str) -> SimpleNamespace:
        return SimpleNamespace(file_path=f"documents/{file_id}")

    def download_file(self, file_path: str) -> bytes:
        return self.payload


def make_message(file_name: str = "report.pdf", file_size: int | None = 100, file_id: str = "fid") -> SimpleNamespace:
    return SimpleNamespace(
        document=SimpleNamespace(file_name=file_name, file_size=file_size, file_id=file_id),
        chat=SimpleNamespace(id=77),
        from_user=SimpleNamespace(id=42),
    )


@pytest.fixture
def service_factory(settings):
    def make(ingestion_result=None, generation_result=None):
        user_pipelines = FakeUserPipelines(ingestion_result, generation_result)
        memory_store = FakeMemoryStore()
        service = BotService(
            settings=settings,
            shared=SimpleNamespace(),
            memory_store=memory_store,
            pipelines_factory=lambda shared, store, user_id: user_pipelines,
        )
        return service, user_pipelines, memory_store

    return make
