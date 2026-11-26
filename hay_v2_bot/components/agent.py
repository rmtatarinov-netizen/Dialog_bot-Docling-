from __future__ import annotations

from haystack.components.agents import Agent
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.tools import Tool
from haystack.utils import Secret

from hay_v2_bot.config import Settings

SYSTEM_PROMPT = """
Ты умный личный помощник в Telegram. Отвечай на языке собеседника, по умолчанию по-русски.
Веди себя как реальный помощник: помни предыдущие реплики, учитывай контекст, уточняй,
если информации не хватает, и не выдумывай факты о пользователе.

Долговременный контекст о пользователе:
{{memory}}

Контекст из загруженных документов (если есть):
{{document_context}}

Используй этот контекст в ответе. Если контекст пуст, просто продолжай диалог.
Когда пользователь просит факт или картинку про собаку или кошку, используй соответствующий инструмент.
Картинку, полученную инструментом, обязательно описывает сама модель OpenAI: породу и краткую историю.
Для вопросов о текущих событиях используй web_search, если он доступен.
Если ответ опирается на документы, кратко укажи источник: название файла и страницу, когда она известна.
"""

AGENT_STATE_SCHEMA = {
    "image_url": {"type": str},
}


def build_agent(settings: Settings, tools: list[Tool]) -> Agent:
    return Agent(
        chat_generator=OpenAIChatGenerator(
            api_key=Secret.from_token(settings.proxy_api_key),
            api_base_url=settings.proxy_base_url,
            model=settings.openai_model,
        ),
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        state_schema=AGENT_STATE_SCHEMA,
        max_agent_steps=settings.max_agent_steps,
        raise_on_tool_invocation_failure=False,
    )
