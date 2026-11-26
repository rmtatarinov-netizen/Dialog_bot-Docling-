import os
import uuid

import pinecone
import pytest
from dotenv import load_dotenv

from agent_tools import (
    get_random_cat_fact,
    get_random_cat_image,
    get_random_dog_fact,
    get_random_dog_image,
)
from haystack_agent import PersonalAssistant

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("RUN_INTEGRATION") != "1",
        reason="Set RUN_INTEGRATION=1 to call external APIs",
    ),
]


@pytest.fixture
def real_assistant():
    load_dotenv()
    if not os.getenv("PINECONE_API_KEY") or not os.getenv("PROXYAPI_API_KEY"):
        pytest.skip("PINECONE_API_KEY and PROXYAPI_API_KEY are required")

    assistant = PersonalAssistant()
    user_id = uuid.uuid4().int % 1_000_000_000
    yield assistant, user_id
    client = pinecone.Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    client.Index(assistant.index_name).delete(
        delete_all=True, namespace=f"user_{user_id}"
    )


def test_real_memory_and_answer(real_assistant):
    assistant, user_id = real_assistant

    first, _ = assistant.handle(user_id, "Меня зовут Тест. Я люблю кофе.")
    assert first.strip()

    memories = assistant.recall(user_id, "что я люблю?")
    assert "кофе" in memories.lower()

    answer, _ = assistant.handle(user_id, "Коротко ответь, что я люблю?")
    assert answer.strip()


def test_real_dog_tools():
    load_dotenv()
    if not os.getenv("PROXYAPI_API_KEY") or not os.getenv("PROXYAPI_BASE_URL"):
        pytest.skip("PROXYAPI_API_KEY and PROXYAPI_BASE_URL are required")

    fact = get_random_dog_fact.function()
    image = get_random_dog_image.function()

    assert fact.startswith("Случайный факт о собаках:")
    assert image["url"].startswith("https://")
    assert image["description"].strip()


def test_real_cat_tools():
    load_dotenv()
    if not os.getenv("PROXYAPI_API_KEY") or not os.getenv("PROXYAPI_BASE_URL"):
        pytest.skip("PROXYAPI_API_KEY and PROXYAPI_BASE_URL are required")

    fact = get_random_cat_fact.function()
    image = get_random_cat_image.function()

    assert fact.startswith("Случайный факт о кошках:")
    assert image["url"].startswith("https://")
    assert image["description"].strip()
