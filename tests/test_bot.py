import importlib
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def bot_module(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-token")
    fake_assistant = SimpleNamespace(
        index_name="test-index",
        handle=Mock(return_value=("Ответ", None)),
    )
    telebot_instance = Mock()
    telebot_instance.message_handler.return_value = lambda func: func
    monkeypatch.setattr("haystack_agent.PersonalAssistant", lambda: fake_assistant)
    monkeypatch.setattr("telebot.TeleBot", lambda token: telebot_instance)
    sys.modules.pop("bot_v1", None)
    module = importlib.import_module("bot_v1")
    yield module, fake_assistant, telebot_instance
    sys.modules.pop("bot_v1", None)


def test_bot_uses_only_haystack_assistant(bot_module):
    module, fake_assistant, telebot_instance = bot_module

    assert module.assistant is fake_assistant
    assert not hasattr(module, "USE_HAYSTACK_AGENT")
    assert not hasattr(module, "memory")
    assert not hasattr(module, "llm")
    assert telebot_instance.message_handler.call_count == 1
    assert callable(telebot_instance.message_handler.call_args.kwargs["func"])


def test_handle_message_calls_assistant_and_sends_photo(bot_module, telegram_message):
    module, fake_assistant, telebot_instance = bot_module
    fake_assistant.handle.return_value = ("Ответ", "https://example.com/dog.jpg")
    telebot_instance.reset_mock()

    module.handle_message(telegram_message("Покажи собаку"))

    fake_assistant.handle.assert_called_once_with(
        42,
        "Покажи собаку",
        chat_id=77,
        username="tester",
        first_name="Test",
    )
    telebot_instance.send_message.assert_called_once_with(77, "Ответ")
    telebot_instance.send_photo.assert_called_once_with(77, "https://example.com/dog.jpg")


def test_handle_message_command_does_not_call_assistant(bot_module, telegram_message):
    module, fake_assistant, telebot_instance = bot_module
    telebot_instance.reset_mock()

    module.handle_message(telegram_message("/start"))

    fake_assistant.handle.assert_not_called()
    telebot_instance.send_message.assert_called_once_with(77, module.WELCOME_MESSAGE)


def test_handle_message_non_text(bot_module, telegram_message):
    module, fake_assistant, telebot_instance = bot_module
    telebot_instance.reset_mock()

    module.handle_message(telegram_message(None))

    fake_assistant.handle.assert_not_called()
    telebot_instance.send_message.assert_called_once_with(
        77, "Я понимаю только текстовые сообщения."
    )


def test_handle_message_reports_assistant_error(bot_module, telegram_message):
    module, fake_assistant, telebot_instance = bot_module
    fake_assistant.handle.side_effect = RuntimeError("boom")
    telebot_instance.reset_mock()

    module.handle_message(telegram_message("Привет"))

    telebot_instance.send_message.assert_called_once_with(
        77, "Что-то пошло не так. Попробуйте ещё раз."
    )
    telebot_instance.send_photo.assert_not_called()


def test_bot_launcher_runs_v2_main(monkeypatch):
    import importlib

    calls = []
    monkeypatch.setattr("hay_v2_bot.main.main", lambda: calls.append("called"))
    module = importlib.import_module("bot")

    module.v2_main.main()

    assert calls == ["called"]
