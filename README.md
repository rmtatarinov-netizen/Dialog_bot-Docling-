# Telegram-бот помощник с долговременной памятью

Бот на `pyTelegramBotAPI`, построенный на Haystack `Agent`. Общение идёт через OpenAI-совместимый ProxyAPI, долговременная память хранится в отдельном vector index Pinecone.

## Состав проекта

- `bot.py` — телеграм-бот: команды, диалог, вызов `PersonalAssistant`, отправка текста и картинок.
- `haystack_agent.py` — Haystack `Agent`, per-user память в Pinecone, история диалога и вызов инструментов.
- `agent_tools.py` — инструменты агента: факты и картинки собак и кошек с vision-описанием, веб-поиск SerperDev.
- `requirements.txt` — зависимости.
- `.env` — локальные настройки и ключи (не добавлять в Git).
- `.env.example` — шаблон настроек без секретов.
- `bot.log` — лог работы бота, создаётся при первом запуске рядом с `bot.py`.

## Установка

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Заполните `.env` своими значениями. Этот файл локальный: его не нужно добавлять в Git.

## Настройка `.env`

| Переменная | Назначение | Значение по умолчанию |
| --- | --- | --- |
| `TELEGRAM_BOT_TOKEN` | Токен бота от @BotFather | обязательно |
| `PINECONE_API_KEY` | Ключ Pinecone | обязательно |
| `PINECONE_HAYSTACK_INDEX_NAME` | Векторный индекс для памяти | `haystack-memory` |
| `PINECONE_CLOUD` | Облако для серверлесс-индекса | `aws` |
| `PINECONE_REGION` | Регион индекса | `us-east-1` |
| `PINECONE_DIMENSION` | Размерность векторов | `1536` |
| `PINECONE_METRIC` | Метрика сходства | `cosine` |
| `PINECONE_INDEX_READY_TIMEOUT` | Ожидание готовности индекса, сек | `60` |
| `PROXYAPI_API_KEY` | Ключ ProxyAPI для чата, vision и эмбеддингов | обязательно |
| `PROXYAPI_BASE_URL` | Base URL ProxyAPI | обязательно |
| `OPENAI_MODEL` | Чатовая модель для ответов | `gpt-4o-mini` |
| `SERPERDEV_API_KEY` | Ключ SerperDev; пустое значение отключает `web_search` | не обязательно |

Для эмбеддингов используется модель `text-embedding-3-small` из константы `EMBEDDING_MODEL` в `haystack_agent.py` (1536 измерений). Она отделена от чатовой модели: `OPENAI_MODEL` на эмбеддинги не влияет.

## Запуск

```bash
python bot.py
```

Бот запускается в режиме `infinity_polling()`. Команды: `/start`, `/help` — справка.

## Тесты

Unit-тесты не обращаются к внешним API:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

Интеграционные тесты включаются отдельно и обращаются к Pinecone, ProxyAPI, dogapi, TheCatAPI, MeowFacts и catfact.ninja:

```bash
RUN_INTEGRATION=1 python -m pytest -m integration
```

Они создают временный namespace `user_<random>` и удаляют его после завершения.

## Как работает память

Бот использует отдельный обычный vector index `PINECONE_HAYSTACK_INDEX_NAME` с метрикой `cosine` и размерностью 1536. Индекс создаётся автоматически с помощью `ServerlessSpec(cloud=PINECONE_CLOUD, region=PINECONE_REGION)`; на Starter тарифе можно использовать до 5 индексов.

1. Векторная память хранится в namespace `user_<telegram_id>`, поэтому данные разных пользователей не смешиваются.
2. Перед ответом агент получает до 5 релевантных сообщений из Pinecone через `PineconeEmbeddingRetriever` и последние 10 реплик из оперативной памяти.
3. После ответа сохраняются обе реплики: пользователя и ассистента.
4. Агент использует инструменты:
   - `get_random_dog_fact` — случайный факт с `https://dogapi.dog/api/v2/facts`;
   - `get_random_dog_image` — случайная картинка с `https://dogapi.dog/api/v2/breeds/image`, описание породы и истории генерируется моделью OpenAI через vision; ссылка на картинку возвращается в state и бот отправляет её отдельным сообщением;
   - `get_random_cat_fact` — случайный факт из `https://meowfacts.herokuapp.com/?lang=rus`, при недоступности — с `https://catfact.ninja/fact`;
   - `get_random_cat_image` — случайная картинка из `https://api.thecatapi.com/v1/images/search`, при недоступности — с `https://cataas.com/cat`; описание породы и истории генерируется моделью OpenAI через vision;
   - `web_search` — `SerperDevWebSearch`, подключается только при заданном `SERPERDEV_API_KEY`.

## Логирование

Логи выводятся одновременно в консоль и в `bot.log`. Файл вращается при достижении 5 MB, хранится до 3 предыдущих копий (`bot.log.1`, `bot.log.2`, `bot.log.3`). Уровень по умолчанию — `INFO`; отладочные строки `DEBUG` (поиск памяти, сохранение реплик) включаются заменой `log.setLevel(logging.INFO)` на `log.setLevel(logging.DEBUG)` в `bot.py`.

В логи не попадают токены, ключи и текст сообщений — только идентификаторы, метрики и служебные действия. Ошибки обработки сообщений пишутся вместе с трассировкой через `logger.exception()`.

## Безопасность

- `.env` и `bot.log` не следует коммитить: добавьте их в `.gitignore`.
- Ключи Pinecone, ProxyAPI и SerperDev читаются только из окружения и нигде не логируются.

## Устранение неполадок

- `Network is unreachable` при обращении к `api.telegram.org`: на машине работает IPv4, но IPv6-маршрут отсутствует. В `bot.py` для HTTP-запросов TeleBot принудительно включён IPv4 (`allowed_gai_family = socket.AF_INET`), поэтому повторяющихся ошибок `getMe` быть не должно.
- `python: команда не найдена`: в `~/.local/bin/python` установлена обёртка, которая в каталоге проекта запускает `.venv/bin/python`, а вне проекта — системный `python3`. Активированный venv имеет приоритет и работает как раньше.
- Если бот всё равно не отвечает, проверьте в логах строки `Bot initialized` и `Starting Telegram bot`, затем отправьте боту `/start`.
