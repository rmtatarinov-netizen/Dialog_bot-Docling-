from types import SimpleNamespace

import pytest
from haystack.dataclasses import ChatMessage, ImageContent

import agent_tools
from agent_tools import (
    _format_image_result,
    _format_search_results,
    build_tools,
    get_random_cat_fact,
    get_random_cat_image,
    get_random_dog_fact,
    get_random_dog_image,
)


class FakeResponse:
    def __init__(
        self,
        data=None,
        content=b"image",
        headers=None,
        url="https://example.com/dog.jpg",
        payload=None,
    ):
        self.data = data
        self.content = content
        self.headers = headers or {"Content-Type": "image/jpeg"}
        self.url = url
        self.payload = payload
        self.status_checked = False

    def raise_for_status(self):
        self.status_checked = True

    def json(self):
        return self.payload if self.payload is not None else {"data": self.data}


class FakeVisionGenerator:
    def __init__(self, text="Это собака."):
        self.text = text
        self.messages = []

    def run(self, messages):
        self.messages.append(messages)
        return {"replies": [ChatMessage.from_assistant(self.text)]}


def test_get_random_dog_fact_success(monkeypatch):
    response = FakeResponse([{"attributes": {"body": "Собаки умеют плавать."}}])
    get = lambda *args, **kwargs: response
    monkeypatch.setattr(agent_tools.requests, "get", get)

    result = get_random_dog_fact.function()

    assert result == "Случайный факт о собаках: Собаки умеют плавать."
    assert response.status_checked


def test_get_random_dog_fact_empty_response(monkeypatch):
    monkeypatch.setattr(
        agent_tools.requests, "get", lambda *args, **kwargs: FakeResponse([])
    )

    with pytest.raises(RuntimeError, match="пустой ответ"):
        get_random_dog_fact.function()


def test_get_random_dog_image_uses_vision_and_exposes_url(monkeypatch):
    response = FakeResponse(content=b"binary", url="https://images.example/dog.jpg")
    generator = FakeVisionGenerator("Это корги. Порода известна в Великобритании.")
    monkeypatch.setattr(agent_tools.requests, "get", lambda *args, **kwargs: response)
    monkeypatch.setattr(agent_tools, "_vision_client", lambda: generator)

    result = get_random_dog_image.function()

    assert result["url"] == "https://images.example/dog.jpg"
    assert result["description"] == "Это корги. Порода известна в Великобритании."
    assert get_random_dog_image.outputs_to_state == {
        "image_url": {"source": "url"}
    }
    assert _format_image_result(result).endswith("https://images.example/dog.jpg")
    message = generator.messages[0][0]
    assert len(message._content) == 2
    image = message._content[1]
    assert isinstance(image, ImageContent)
    assert image.base64_image


def test_get_random_cat_fact_success(monkeypatch):
    response = FakeResponse(["Кошки спят больше 12 часов в сутки."])
    monkeypatch.setattr(agent_tools.requests, "get", lambda *args, **kwargs: response)

    result = get_random_cat_fact.function()

    assert result == "Случайный факт о кошках: Кошки спят больше 12 часов в сутки."
    assert response.status_checked


def test_get_random_cat_fact_fallback(monkeypatch):
    responses = [
        FakeResponse([]),
        FakeResponse(payload={"fact": "У кошек уникальные отпечатки носов."}),
    ]
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        return responses[len(calls) - 1]

    monkeypatch.setattr(agent_tools.requests, "get", fake_get)

    result = get_random_cat_fact.function()

    assert result == "Случайный факт о кошках: У кошек уникальные отпечатки носов."
    assert calls == [agent_tools.CAT_FACT_URL, agent_tools.CAT_FACT_FALLBACK_URL]


def test_get_random_cat_image_uses_vision_and_exposes_url(monkeypatch):
    def fake_get(url, **kwargs):
        if url == agent_tools.CAT_IMAGE_URL:
            return FakeResponse(payload=[{"url": "https://images.example/cat.jpg"}])
        return FakeResponse(content=b"binary", url="https://images.example/cat.jpg")

    generator = FakeVisionGenerator("Это сиамская кошка. Порода происходит из Таиланда.")
    monkeypatch.setattr(agent_tools.requests, "get", fake_get)
    monkeypatch.setattr(agent_tools, "_vision_client", lambda: generator)

    result = get_random_cat_image.function()

    assert result["url"] == "https://images.example/cat.jpg"
    assert result["description"] == "Это сиамская кошка. Порода происходит из Таиланда."
    assert get_random_cat_image.outputs_to_state == {"image_url": {"source": "url"}}
    assert _format_image_result(result).endswith("https://images.example/cat.jpg")
    message = generator.messages[0][0]
    assert len(message._content) == 2
    assert isinstance(message._content[1], ImageContent)
    assert message._content[1].base64_image


def test_get_random_cat_image_fallback(monkeypatch):
    def fake_get(url, **kwargs):
        if url == agent_tools.CAT_IMAGE_URL:
            return FakeResponse(payload=[])
        if url == agent_tools.CAT_IMAGE_FALLBACK_URL:
            return FakeResponse(
                payload={"url": "https://images.example/cataas.jpg"},
                url="https://images.example/cataas.jpg",
            )
        return FakeResponse(content=b"binary", url="https://images.example/cataas.jpg")

    monkeypatch.setattr(agent_tools.requests, "get", fake_get)
    monkeypatch.setattr(agent_tools, "_vision_client", lambda: FakeVisionGenerator("Это кошка."))

    result = get_random_cat_image.function()

    assert result["url"] == "https://images.example/cataas.jpg"
    assert result["description"] == "Это кошка."


def test_build_tools_without_serper_key():
    assert [tool.name for tool in build_tools()] == [
        "get_random_dog_fact",
        "get_random_dog_image",
        "get_random_cat_fact",
        "get_random_cat_image",
    ]


def test_build_tools_with_serper_key(monkeypatch):
    monkeypatch.setenv("SERPERDEV_API_KEY", "test-key")
    names = [tool.name for tool in build_tools()]
    assert names == [
        "get_random_dog_fact",
        "get_random_dog_image",
        "get_random_cat_fact",
        "get_random_cat_image",
        "web_search",
    ]


def test_format_search_results():
    documents = [
        SimpleNamespace(content="Первый результат", meta={"link": "https://one.example"}),
        SimpleNamespace(content="Второй результат", meta={}),
    ]
    formatted = _format_search_results(documents)
    assert "Первый результат" in formatted
    assert "https://one.example" in formatted
    assert "Второй результат" in formatted
    assert _format_search_results([]) == "Ничего не найдено."
