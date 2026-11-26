from __future__ import annotations

import base64
import logging
import os
from typing import Any

import requests
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage, ImageContent
from haystack.tools import ComponentTool, Tool, tool
from haystack.utils import Secret
from haystack_integrations.components.websearch.serperdev import SerperDevWebSearch

from hay_v2_bot.config import Settings
from hay_v2_bot.logging_utils import redact

logger = logging.getLogger(__name__)

DOG_FACT_URL = "https://dogapi.dog/api/v2/facts"
DOG_IMAGE_URL = "https://dogapi.dog/api/v2/breeds/image"
CAT_FACT_URL = "https://meowfacts.herokuapp.com/"
CAT_FACT_FALLBACK_URL = "https://catfact.ninja/fact"
CAT_IMAGE_URL = "https://api.thecatapi.com/v1/images/search"
CAT_IMAGE_FALLBACK_URL = "https://cataas.com/cat?json=true"
REQUEST_TIMEOUT = 20

_vision_generator: OpenAIChatGenerator | None = None


def configure_vision(settings: Settings) -> None:
    global _vision_generator
    _vision_generator = OpenAIChatGenerator(
        api_key=Secret.from_token(settings.proxy_api_key),
        api_base_url=settings.proxy_base_url,
        model=settings.openai_model,
    )


def _vision_client() -> OpenAIChatGenerator:
    global _vision_generator
    if _vision_generator is None:
        base_url = os.getenv("PROXYAPI_BASE_URL")
        if not base_url:
            raise ValueError("PROXYAPI_BASE_URL is not set")
        _vision_generator = OpenAIChatGenerator(
            api_key=Secret.from_env_var("PROXYAPI_API_KEY"),
            api_base_url=base_url,
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        )
    return _vision_generator


def _format_image_result(result: Any) -> str:
    if not isinstance(result, dict):
        return str(result)
    return f"{result.get('description', '')}\nСсылка на картинку: {result.get('url', '')}".strip()


def _format_search_results(documents: Any) -> str:
    if not isinstance(documents, list) or not documents:
        return "Ничего не найдено."
    lines = []
    for document in documents:
        content = getattr(document, "content", str(document))
        link = getattr(document, "meta", {}).get("link", "")
        lines.append(f"{content}\nИсточник: {link}" if link else str(content))
    return "\n\n".join(lines)


def _describe_image(response: Any, prompt: str) -> dict[str, str]:
    mime_type = response.headers.get("Content-Type", "image/jpeg").split(";")[0].strip()
    image = ImageContent(
        base64_image=base64.b64encode(response.content).decode("ascii"),
        mime_type=mime_type,
        detail="low",
    )
    reply = _vision_client().run([ChatMessage.from_user(content_parts=[prompt, image])])["replies"][0]
    description = reply.text.strip() if reply.text else "Не удалось описать картинку."
    result = {"url": response.url, "description": description}
    logger.info("Image described: url=%s description=%s", redact(response.url), redact(description))
    return result


def _fetch_cat_image_url() -> str:
    try:
        response = requests.get(
            CAT_IMAGE_URL,
            params={"limit": 1, "mime_types": "jpg,png"},
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        images = response.json()
        url = images[0].get("url") if isinstance(images, list) and images else None
        if isinstance(url, str) and url:
            return url
    except Exception:
        logger.warning("TheCatAPI unavailable, falling back to cataas.com", exc_info=True)

    response = requests.get(CAT_IMAGE_FALLBACK_URL, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    data = response.json()
    url = data.get("url") if isinstance(data, dict) else None
    if isinstance(url, str) and url:
        logger.info("Cat image URL selected: %s", redact(url))
        return url
    raise RuntimeError("Cat image API вернул пустой ответ")


@tool(
    name="get_random_dog_fact",
    description="Получить случайный факт о собаках из бесплатного публичного API",
)
def get_random_dog_fact() -> str:
    response = requests.get(DOG_FACT_URL, params={"limit": 1}, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    facts = response.json().get("data") or []
    if not facts:
        raise RuntimeError("Dog fact API вернул пустой ответ")
    fact = facts[0]["attributes"]["body"]
    result = f"Случайный факт о собаках: {fact}"
    logger.info("Tool get_random_dog_fact: %s", redact(result))
    return result


@tool(
    name="get_random_dog_image",
    description=(
        "Получить случайную картинку собаки из бесплатного API, отправить её в OpenAI "
        "и получить описание породы и краткую историю её происхождения"
    ),
    outputs_to_string={"handler": _format_image_result},
    outputs_to_state={"image_url": {"source": "url"}},
)
def get_random_dog_image() -> dict[str, str]:
    logger.info("Tool get_random_dog_image: url=%s", redact(DOG_IMAGE_URL))
    response = requests.get(DOG_IMAGE_URL, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    prompt = (
        "На картинке случайная собака. Определи породу по возможности. "
        "Кратко расскажи на русском языке, как эта порода получилась и чем она известна. "
        "Если породу определить нельзя, скажи об этом и опиши внешний вид собаки."
    )
    return _describe_image(response, prompt)


@tool(
    name="get_random_cat_fact",
    description="Получить случайный факт о кошках из бесплатного публичного API",
)
def get_random_cat_fact() -> str:
    try:
        response = requests.get(CAT_FACT_URL, params={"lang": "rus"}, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        facts = response.json().get("data") or []
        fact = next(
            (item.strip() for item in facts if isinstance(item, str) and item.strip()),
            "",
        )
        if not fact:
            raise RuntimeError("MeowFacts вернул пустой ответ")
    except Exception:
        logger.warning("MeowFacts unavailable, falling back to catfact.ninja", exc_info=True)
        response = requests.get(CAT_FACT_FALLBACK_URL, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        fact = str(response.json().get("fact") or "").strip()
        if not fact:
            raise RuntimeError("Cat fact API вернул пустой ответ")
    result = f"Случайный факт о кошках: {fact}"
    logger.info("Tool get_random_cat_fact: %s", redact(result))
    return result


@tool(
    name="get_random_cat_image",
    description=(
        "Получить случайную картинку кошки из бесплатного API, отправить её в OpenAI "
        "и получить описание породы и краткой истории её происхождения"
    ),
    outputs_to_string={"handler": _format_image_result},
    outputs_to_state={"image_url": {"source": "url"}},
)
def get_random_cat_image() -> dict[str, str]:
    image_url = _fetch_cat_image_url()
    logger.info("Tool get_random_cat_image: url=%s", redact(image_url))
    response = requests.get(image_url, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    prompt = (
        "На картинке случайная кошка. Определи породу по возможности. "
        "Кратко расскажи на русском языке, как эта порода получилась и чем она известна. "
        "Если породу определить нельзя, скажи об этом и опиши внешний вид кошки."
    )
    return _describe_image(response, prompt)


def build_tools(settings: Settings) -> list[Tool]:
    tools: list[Tool] = [
        get_random_dog_fact,
        get_random_dog_image,
        get_random_cat_fact,
        get_random_cat_image,
    ]
    if settings.serper_api_key:
        search = SerperDevWebSearch(
            api_key=Secret.from_token(settings.serper_api_key), top_k=3
        )
        tools.append(
            ComponentTool(
                component=search,
                name="web_search",
                description="Искать актуальную информацию в интернете через SerperDev",
                outputs_to_string={"source": "documents", "handler": _format_search_results},
            )
        )
    else:
        logger.info("SERPERDEV_API_KEY is not set, web_search tool is disabled")
    return tools
