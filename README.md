# Telegram-бот помощник с долговременной памятью

Бот на `pyTelegramBotAPI`, который общается с пользователем через OpenAI-совместимый ProxyAPI и хранит информацию о пользователе в Pinecone через `PineconeManager`.

## Состав проекта

- `bot.py` — телеграм-бот: команды, диалог, получение контекста из памяти, вызов LLM.
- `pinecone_manager.py` — работа с Pinecone: запись документов и векторов, чтение по тексту и по вектору, дедупликация через `remember()`.
- `check_pinecone.py` — проверка подключения к Pinecone и поиска через менеджер.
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
| `PINECONE_INDEX_NAME` | Имя индекса | обязательно |
| `PINECONE_NAMESPACE` | Базовый namespace менеджера | `""` (по умолчанию) |
| `PINECONE_CLOUD` | Облако для серверлесс-индекса | `aws` |
| `PINECONE_REGION` | Регион индекса | `us-east-1` |
| `PINECONE_DIMENSION` | Размерность векторов | `1536` |
| `PINECONE_METRIC` | Метрика сходства | `cosine` |
| `PINECONE_INDEX_READY_TIMEOUT` | Ожидание готовности индекса, сек | `60` |
| `PROXYAPI_API_KEY` | Ключ ProxyAPI для чата и эмбеддингов | обязательно |
| `PROXYAPI_BASE_URL` | Base URL ProxyAPI | обязательно |
| `OPENAI_MODEL` | Чатовая модель для ответов | `gpt-4o-mini` |

Для эмбеддингов используется модель из константы `DEFAULT_EMBEDDING_MODEL` в `pinecone_manager.py` (`text-embedding-3-small`, 1536 измерений). Она отделена от чатовой модели: `OPENAI_MODEL` на эмбеддинги не влияет.

## Запуск

```bash
python bot.py
```

Бот запускается в режиме `infinity_polling()`. Команды: `/start`, `/help` — справка.

## Как работает память

1. Каждое текстовое сообщение попадает в персональный namespace `user_<telegram_id>`, поэтому данные разных пользователей не смешиваются.
2. Перед ответом бот ищет до 5 ближайших сохранённых фрагментов (`query_by_text`) и передаёт их в системный контекст LLM.
3. Сообщение сохраняется через `remember(..., on_duplicate="update")`:
   - `score < SIMILARITY_THRESHOLD` — новая информация, создаётся новая запись (`action="created"`);
   - `score >= SIMILARITY_THRESHOLD` — дубликат или вариация: по умолчанию запись пропускается (`action="skipped"`), в боте включено обновление существующего слота (`action="updated"`).
4. Граница сходства задаётся константой `SIMILARITY_THRESHOLD` в начале `pinecone_manager.py` (сейчас `0.72` — перефразы вроде «Хочу на Марс» и «Я полечу на Марс» дают сходство ~`0.75`); её можно изменить в файле или переопределить аргументом `threshold=` в конкретном вызове.
5. Последние 10 реплик диалога хранятся в оперативной памяти для связности ответов; долговременная память полностью находится в Pinecone.

Каждое сохранение пишется в консоль и `bot.log` в формате `Memory status: action: created|updated|skipped | score: ...`, поэтому срабатывание фильтра дубликатов видно по строке `action: updated` или `action: skipped`.

`remember()` требует индекс с метрикой `cosine`. Если индекс создан с другой метрикой, метод выбросит `ValueError`.

Менеджер автоматически определяет тип индекса. Для обычного индекса он работает через vectors API, для индекса с document schema — через documents API: поиск по тексту выполняется серверной моделью эмбеддинга, а `query_by_vector()` доступен только при наличии поля `dense_vector` в схеме.

## Проверка подключения

```bash
python check_pinecone.py
```

Скрипт подключается к индексу из `.env`, печатает его статус и статистику, проверяет поиск по тексту и по вектору (если схема это поддерживает), затем записывает и удаляет временную запись в namespace `connection_check`. Флаги: `--read-only` (без записи), `--namespace`, `--text`, `--top-k`.

## Примеры использования менеджера

```python
from pinecone_manager import PineconeManager

memory = PineconeManager()

memory.add_document("Меня зовут Анна", {"source": "telegram"})
memory.add_vector("vec-1", [0.1, 0.2, 0.3], {"kind": "example"})

memory.upsert_documents(
    [{"text": "Люблю кофе", "source": "profile"}, "Работаю в Москве"],
    namespace="user_123",
)

result = memory.remember(
    "Мне 31 год",
    metadata={"source": "telegram"},
    namespace="user_123",
    on_duplicate="update",
)
print(result["action"])

for match in memory.query_by_text("сколько мне лет?", namespace="user_123"):
    print(match["id"], match["score"], match["metadata"])

for match in memory.query_by_vector([0.1, 0.2, 0.3], top_k=3):
    print(match["id"], match["score"])

memory.delete_by_ids(["vec-1"])
```

## Логирование

Логи выводятся одновременно в консоль и в `bot.log`. Файл вращается при достижении 5 MB, хранится до 3 предыдущих копий (`bot.log.1`, `bot.log.2`, `bot.log.3`). Уровень по умолчанию — `INFO`; отладочные строки `DEBUG` (поиск, размер контекста, действия `remember()`) включаются заменой `log.setLevel(logging.INFO)` на `log.setLevel(logging.DEBUG)` в `bot.py`.

Пример строки лога:

```text
2026-11-25 21:30:00 INFO bot: Memory action=created score=0.42 user=42
```

В логи не попадают токены, ключи и текст сообщений — только идентификаторы, метрики и служебные действия. Ошибки обработки сообщений пишутся вместе с трассировкой через `logger.exception()`.

## Безопасность

- `.env` и `bot.log` не следует коммитить: добавьте их в `.gitignore`.
- Ключи Pinecone и ProxyAPI читаются только из окружения и нигде не логируются.

## Устранение неполадок

- `Network is unreachable` при обращении к `api.telegram.org`: на машине работает IPv4, но IPv6-маршрут отсутствует. В `bot.py` для HTTP-запросов TeleBot принудительно включён IPv4 (`allowed_gai_family = socket.AF_INET`), поэтому повторяющихся ошибок `getMe` быть не должно.
- `python: команда не найдена`: в `~/.local/bin/python` установлена обёртка, которая в каталоге проекта запускает `.venv/bin/python`, а вне проекта — системный `python3`. Активированный venv имеет приоритет и работает как раньше.
- Если бот всё равно не отвечает, проверьте в логах строки `Bot initialized` и `Starting Telegram bot`, затем отправьте боту `/start`.
