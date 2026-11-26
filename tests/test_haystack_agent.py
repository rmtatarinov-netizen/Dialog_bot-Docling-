from types import SimpleNamespace

import pytest
from haystack import Document
from haystack.dataclasses import ChatMessage

from conftest import FakeAgent, FakeRetriever
from haystack_agent import (
    MAX_FACT_LENGTH,
    MEMORY_TOP_K,
    PersonalAssistant,
)


def make_document(text, role, timestamp):
    return Document(
        content=text,
        meta={"role": role, "timestamp": timestamp},
    )


def test_recall_formats_sorted_unique_and_truncated(assistant_harness):
    long_text = "м" * (MAX_FACT_LENGTH + 50)
    assistant_harness.retrievers["user_42"] = FakeRetriever(
        documents=[
            make_document("Старое сообщение", "assistant", 100),
            make_document("  Новое   сообщение  ", "user", 300),
            make_document("Новое сообщение", "user", 200),
            make_document(long_text, "user", 400),
        ]
    )

    result = assistant_harness.recall(42, "что помнишь?")

    lines = result.splitlines()
    assert lines[0].startswith(f"- [user] {'м' * MAX_FACT_LENGTH}…")
    assert "- [user] Новое сообщение" in lines
    assert "- [assistant] Старое сообщение" in lines
    assert lines.count("- [user] Новое сообщение") == 1
    assert assistant_harness.text_embedder.calls == ["что помнишь?"]
    assert assistant_harness.retrievers["user_42"].calls == [[0.1, 0.2, 0.3]]


def test_remember_skips_none_metadata_and_writes_with_overwrite(assistant_harness):
    assistant_harness.remember(
        42,
        "user",
        "Люблю кофе",
        {"chat_id": 7, "username": None, "first_name": "Test"},
    )

    document = assistant_harness.document_embedder.calls[0][0]
    assert document.content == "Люблю кофе"
    assert document.meta["user_id"] == 42
    assert document.meta["role"] == "user"
    assert document.meta["source"] == "telegram"
    assert document.meta["chat_id"] == 7
    assert document.meta["first_name"] == "Test"
    assert "username" not in document.meta
    assert assistant_harness.stores["user_42"].documents == [document]


def test_recent_messages_preserves_order(assistant_harness):
    assistant_harness.histories[42].extend(
        [
            {"user": "Привет", "assistant": "Здравствуй"},
            {"user": "Как дела?", "assistant": "Хорошо"},
        ]
    )

    messages = assistant_harness.recent_messages(42)

    assert [(message.role.value, message.text) for message in messages] == [
        ("user", "Привет"),
        ("assistant", "Здравствуй"),
        ("user", "Как дела?"),
        ("assistant", "Хорошо"),
    ]


def test_handle_uses_memory_and_saves_both_turns(assistant_harness):
    assistant_harness.agent = FakeAgent(
        {
            "last_message": ChatMessage.from_assistant("  Привет! Ты любишь кофе.  "),
            "image_url": "https://example.com/dog.jpg",
        }
    )

    reply, photo_url = assistant_harness.handle(
        42, "Что я люблю?", chat_id=7, username="tester", first_name="Test"
    )

    assert reply == "Привет! Ты любишь кофе."
    assert photo_url == "https://example.com/dog.jpg"
    call = assistant_harness.agent.calls[0]
    assert call["memory"] == "Нет данных."
    assert call["messages"][-1].text == "Что я люблю?"
    assert len(assistant_harness.document_embedder.calls) == 2
    assert len(assistant_harness.histories[42]) == 1
    assert assistant_harness.histories[42][0]["assistant"] == reply


def test_handle_falls_back_for_empty_reply(assistant_harness):
    assistant_harness.agent = FakeAgent(
        {"last_message": ChatMessage.from_assistant("   "), "image_url": None}
    )

    reply, photo_url = assistant_harness.handle(42, "Привет")

    assert reply == "Не смог сформулировать ответ."
    assert photo_url is None


def test_store_and_retriever_are_cached_per_user(assistant_harness):
    first = assistant_harness._store(42)
    second = assistant_harness._store(42)
    other = assistant_harness._store(43)

    assert first is second
    assert first is not other
    assert first.kwargs["namespace"] == "user_42"
    assert other.kwargs["namespace"] == "user_43"
    assert assistant_harness.retrievers["user_42"].top_k == MEMORY_TOP_K


def test_validate_proxy_configuration(monkeypatch):
    with pytest.raises(ValueError, match="PROXYAPI_API_KEY"):
        PersonalAssistant()


def test_validate_metric(monkeypatch):
    monkeypatch.setenv("PROXYAPI_API_KEY", "key")
    monkeypatch.setenv("PROXYAPI_BASE_URL", "https://api.example")
    monkeypatch.setenv("PINECONE_API_KEY", "key")
    monkeypatch.setenv("PINECONE_METRIC", "euclidean")

    with pytest.raises(ValueError, match="cosine"):
        PersonalAssistant()


def test_validate_pinecone_key(monkeypatch):
    monkeypatch.setenv("PROXYAPI_API_KEY", "key")
    monkeypatch.setenv("PROXYAPI_BASE_URL", "https://api.example")

    with pytest.raises(ValueError, match="PINECONE_API_KEY"):
        PersonalAssistant()


def test_ensure_index_creates_missing_index(monkeypatch):
    created = []

    class FakeClient:
        def list_indexes(self):
            return SimpleNamespace(names=lambda: [])

        def create_index(self, **kwargs):
            created.append(kwargs)

        def describe_index(self, name):
            return SimpleNamespace(status=SimpleNamespace(ready=True))

    monkeypatch.setenv("PINECONE_API_KEY", "key")
    monkeypatch.setattr("haystack_agent.pinecone.Pinecone", lambda api_key: FakeClient())

    assistant = PersonalAssistant.__new__(PersonalAssistant)
    assistant.index_name = "test-index"
    assistant.dimension = 1536
    assistant.metric = "cosine"
    assistant.cloud = "aws"
    assistant.region = "us-east-1"
    assistant._ensure_index()

    assert len(created) == 1
    assert created[0]["name"] == "test-index"
    assert created[0]["dimension"] == 1536
    assert "timestamp" not in created[0]
