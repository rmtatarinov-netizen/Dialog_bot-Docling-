# hay_v2_bot

Модульная версия Telegram-бота на Haystack 3.5 с Docling, Pinecone и долговременной памятью.

## Структура

- `config.py` — настройки из `.env` и обязательные ключи.
- `components/` — Docling-конвертер, обогащение метаданных, краткое резюме, память, инструменты, агент.
- `pipelines/` — пайплайны индексации файлов и генерации ответа.
- `bot/` — Telegram-слой: handlers, service, логирование.
- `main.py` — точка входа.

## Запуск

```bash
.venv/bin/python -m hay_v2_bot.main
```

## Тесты

```bash
.venv/bin/python -m pytest hay_v2_bot/tests
```

Тесты не обращаются к внешним API: Pinecone, ProxyAPI и Docling заменены заглушками.

## Переменные окружения

См. `.env` в корне проекта. Обязательны `TELEGRAM_BOT_TOKEN`, `PINECONE_API_KEY`,
`PROXYAPI_API_KEY`, `PROXYAPI_BASE_URL`. Опционально: `SERPER_API_KEY`, `OPENAI_MODEL`,
`EMBEDDING_MODEL`, `LOG_LEVEL`, `TELEBOT_LOG_LEVEL`.

Логи пишутся в консоль (`stdout`) и в `hay_v2_bot/bot/bot.log`. Полный текст сообщений и ответов
логируется; значения секретов маскируются автоматически.
