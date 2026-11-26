# Интеграция Docling + Haystack: разбор примера RAG

Материал основан на официальном ноутбуке [RAG with Haystack](https://docling-project.github.io/docling/_generated/examples/rag_haystack/), [исходного `.ipynb`](https://raw.githubusercontent.com/docling-project/docling/main/docs/examples/rag_haystack.ipynb), [страницы интеграции Docling в Haystack](https://haystack.deepset.ai/integrations/docling) и [концепции chunking в Docling](https://docling-project.github.io/docling/concepts/chunking/).

> Ссылка `https://docling-project.github.io/docling/examples/rag_haystack/` сейчас отдаёт 404: страницы примеров переехали в каталог `_generated/examples/`. Содержимое ноутбука совпадает с raw-файлом на GitHub.

---

## 1. О чём этот пример

Это классический **RAG** (Retrieval-Augmented Generation): документы пользователя превращаются в векторы, а на вопрос модели подставляются найденные фрагменты, чтобы ответ был основан на реальных источниках, а не только на памяти модели.

Технологический стек из таблицы ноутбука:

| Шаг | Технология | Где выполняется |
| --- | --- | --- |
| Эмбеддинги | Hugging Face / Sentence Transformers (`all-MiniLM-L6-v2`) | локально (💻) |
| Векторное хранилище | Milvus Lite (файл `docling.db`) | локально (💻) |
| Генерация | Hugging Face Inference API (`mistralai/Mixtral-8x7B-Instruct-v0.1`) | удалённо (🌐) |

Ключевой компонент — `DoclingConverter`. Он решает две задачи:

1. умеет читать разные форматы (PDF, DOCX, HTML и др.) и отдавать их в виде Haystack `Document`;
2. сохраняет «богатую» структуру Docling (заголовки, таблицы, координаты на странице), благодаря чему ответ можно привязать к конкретному месту в исходном файле — это называется **document-native grounding**.

---

## 2. Что такое pipeline: четыре разных смысла

В этом примере слово «pipeline» встречается в четырёх значениях. Их важно различать.

### 2.1. Pipeline внутри Docling

Сам Docling устроен как линейный конвейер конвертации документа:

```
PDF/DOCX → backend (текст + координаты + картинка страницы)
         → модель layout-анализа
         → TableFormer (распознавание структуры таблиц)
         → постобработка (язык, порядок чтения, метаданные)
         → DoclingDocument
```

Здесь режимов несколько (`standard`, `vlm`, OCR-варианты); в примере используется стандартный.

### 2.2. Indexing pipeline Haystack

Однократный offline-процесс: «залить» документы в векторную БД.

```
DoclingConverter → [DocumentSplitter] → DocumentEmbedder → DocumentWriter
```

### 2.3. RAG / query pipeline Haystack

Выполняется на каждый вопрос пользователя:

```
вопрос → TextEmbedder → Retriever → PromptBuilder → Generator → AnswerBuilder
```

### 2.4. Агентский цикл Haystack `Agent`

В вашем боте (`haystack_agent.py`) используется `Agent` — это тоже компонент Haystack, но с внутренним циклом:

```
сообщения + State → LLM → tool_calls → результаты инструментов → снова LLM → … → exit condition
```

В Haystack 3.5 `Agent.run()` содержит `while step < max_agent_steps`, поддерживает `state_schema`, `exit_conditions`, хуки и может сам быть вставлен в обычный `Pipeline` как вершина графа (аналогично любому другому компоненту).

---

## 3. Как работает `Pipeline` в Haystack

`Pipeline` — это **направленный граф компонентов с типизированными портами (sockets)**.

- Компонент — класс с декоратором `@component` и методом `run(...) -> dict`. У него объявлены входные и выходные порты с типами: `List[Document]`, `str`, `List[float]`, `List[ChatMessage]` и т.д.
- `Pipeline()` создаёт пустой граф.
- `add_component("name", instance)` добавляет вершину под уникальным именем.
- `connect("comp_a.output", "comp_b.input")` добавляет ребро. Haystack **немедленно проверяет** существование компонентов, совместимость типов и то, не занят ли вход другой связь. Ошибка ловится до запуска моделей.
- Если соединение однозначно, имена портов можно опустить: `connect("converter", "embedder")` означает «соединить единственный подходящий выход `documents` с единственным подходящим входом `documents`».
- `run({"component": {"input_name": value}})` — стартовые данные подаются в конкретные входы конкретных компонентов. Результат — словарь, также ключованный по именам компонентов.
- **Глобальной памяти графа нет**: данные идут только по проводам-связям. Если вопрос нужен в трёх компонентах, его передают отдельно в трёх ключах `run`.
- Синхронный `run()` выполняет компоненты в порядке зависимостей. Асинхронные `run_async()` / `stream()` могут параллелить независимые ветки.
- Граф можно сериализовать в YAML (`to_dict`/`from_dict`) и визуализировать.

Аналогия: конвейер на фабрике. Каждая станция принимает только то, что ей подали проводами; подключить «не к тому разъёму» нельзя — система сразу выдаст ошибку.

---

## 4. Setup из ноутбука

### 4.1. Установка зависимостей

```python
%pip install -q --progress-bar off --no-warn-conflicts \
    docling-haystack haystack-ai docling "pymilvus[milvus-lite]" \
    milvus-haystack sentence-transformers python-dotenv
```

Роль пакетов:

- `docling` — парсер документов и `HybridChunker`;
- `docling-haystack` — интеграция, дающая компонент `DoclingConverter` для Haystack;
- `haystack-ai` — сам фреймворк: `Pipeline`, `Document`, компоненты;
- `milvus-haystack`, `pymilvus[milvus-lite]` — векторное хранилище в локальном файле;
- `sentence-transformers` — локальные модели эмбеддингов;
- `python-dotenv` — чтение `.env`.

Флаг `--no-warn-conflicts` нужен только в подготовленном окружении Colab; в обычном проекте его можно убрать. Для высокой скорости конвертации желателен GPU.

### 4.2. Переменные окружения и константы

```python
import os
from pathlib import Path
from tempfile import mkdtemp

from docling_haystack.converter import ExportType
from dotenv import load_dotenv


def _get_env_from_colab_or_os(key):
    try:
        from google.colab import userdata
        try:
            return userdata.get(key)
        except userdata.SecretNotFoundError:
            pass
    except ImportError:
        pass
    return os.getenv(key)


load_dotenv()
HF_TOKEN = _get_env_from_colab_or_os("HF_TOKEN")
PATHS = ["https://arxiv.org/pdf/2408.09869"]  # Docling Technical Report
EMBED_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
GENERATION_MODEL_ID = "mistralai/Mixtral-8x7B-Instruct-v0.1"
EXPORT_TYPE = ExportType.DOC_CHUNKS
QUESTION = "Which are the main AI models in Docling?"
TOP_K = 3
MILVUS_URI = str(Path(mkdtemp()) / "docling.db")
```

Пояснения:

- `_get_env_from_colab_or_os()` — сначала ищет секрет в Colab `userdata`, затем в обычном `os.environ`; `load_dotenv()` поднимает локальный `.env`.
- `HF_TOKEN` нужен для удалённой генерации; без него квота Inference API меньше.
- `PATHS` — список источников; `DoclingConverter` принимает и локальные пути, и URL.
- `EMBED_MODEL_ID` используется **дважды**: и для эмбеддингов, и как токенайзер `HybridChunker`. Это критично: границы чанков должны совпадать с тем, как модель считает токены. У MiniLM лимит 512 токенов.
- `EXPORT_TYPE` — главный переключатель формы данных; от него зависит, какBUILDится indexing-пайплайн и как потом читаются источники.
- `TOP_K = 3` — сколько фрагментов подмешивается в промпт.
- `MILVUS_URI` — временная папка; при перезапуске ноутбука индекс исчезает. В боевом проекте путь должен быть постоянным.

---

## 5. API `DoclingConverter` (по документации интеграции)

`DoclingConverter` — компонент, который читает пути/URL документов и отдаёт `Document` объекты Haystack.

Параметры конструктора:

| Параметр | Назначение |
| --- | --- |
| `converter` | Экземпляр Docling `DocumentConverter`; по умолчанию системный |
| `convert_kwargs` | Дополнительные параметры конвертации Docling |
| `export_type` | Режим экспорта: `DOC_CHUNKS` (по умолчанию), `MARKDOWN`, `JSON` |
| `md_export_kwargs` | Параметры Markdown-экспорта (для `MARKDOWN`) |
| `chunker` | Экземпляр Docling-чанкера; по умолчанию системный (для `DOC_CHUNKS`) |
| `meta_extractor` | Извлекатель метаданных; по умолчанию системный |

Три режима экспорта:

1. `ExportType.DOC_CHUNKS` — каждый чанк становится отдельным Haystack `Document` (выбран в ноутбуке).
2. `ExportType.MARKDOWN` — весь файл одним `Document` в Markdown; потребуется последующее разбиение (`DocumentSplitter`).
3. `ExportType.JSON` — полная сериализация `DoclingDocument` в JSON-строку (есть в документации интеграции, но не используется в ноутбуке).

Standalone-использование (без пайплайна):

```python
from haystack_integrations.components.converters.docling import DoclingConverter

converter = DoclingConverter()
documents = converter.run(sources=["https://arxiv.org/pdf/2408.09869"])["documents"]
```

В ноутбуке импорт другой и вход называется `paths`:

```python
from docling_haystack.converter import DoclingConverter, ExportType
...
idx_pipe.run({"converter": {"paths": PATHS}})
```

Это расхождение версий пакета: в разных релизах `docling-haystack` компонент доступен либо как `docling_haystack.converter`, либо как `haystack_integrations.components.converters.docling`, а вход — `paths` или `sources`. В своём проекте сверяйтесь с установленной версией (`pip show docling-haystack`).

---

## 6. Chunking в Docling

Есть два подхода:

1. экспортировать `DoclingDocument` в Markdown и резать текстPost-processing;
2. использовать нативные чанкеры Docling, работающие напрямую со структурой документа.

Ноутбук использует второй подход: `HybridChunker(tokenizer=EMBED_MODEL_ID)`.

### 6.1. `BaseChunker`

Базовый интерфейс defining два метода:

- `chunk(dl_doc, **kwargs) -> Iterator[BaseChunk]` — вернуть поток чанков (текст + метаданные);
- `contextualize(chunk) -> str` — сериализация чанка с обогащёнными метаданными, которую обычно и скармливают эмбеддинг-модели.

Благодаря этому интерфейсу чанкер легко заменить на собственный или сторонний.

### 6.2. `HierarchicalChunker`

Создаёт по чанку на каждый найденный элемент `DoclingDocument` (по умолчанию объединяет элементы списков) и прикрепляет заголовки, подписи и другую метаинформацию.

### 6.3. `HybridChunker`

«Гибрид» = иерархическое разбиение + токенизационное уточнение:

1. стартует с результата `HierarchicalChunker`;
2. **split**: слишком крупные (по токенам выбранного токенайзера) чанки дробятся;
3. **merge**: мелкие соседние чанки с одинаковыми заголовками/подписями склеиваются обратно (`merge_peers=True` по умолчанию).

Дополнительные опции для таблиц:

- `repeat_table_header=True` (по умолчанию) — если таблица занимает несколько чанков, заголовок повторяется в каждом;
- `omit_header_on_overflow=False` — если строка помещается в лимит без заголовка, но не помещается с ним, заголовок можно опустить для этой строки.

Если нужен токенайзер OpenAI (например, для `text-embedding-3-small`), ставят `pip install 'docling-core[chunking-openai]'` и импортируют `HybridChunker` из `docling_core.transforms.chunker.hybrid_chunker`; для HuggingFace-токенайзеров — extra `chunking`.

---

## 7. Indexing pipeline: разбор по строкам

```python
from docling_haystack.converter import DoclingConverter
from haystack import Pipeline
from haystack.components.embedders import (
    SentenceTransformersDocumentEmbedder,
    SentenceTransformersTextEmbedder,
)
from haystack.components.preprocessors import DocumentSplitter
from haystack.components.writers import DocumentWriter
from milvus_haystack import MilvusDocumentStore, MilvusEmbeddingRetriever
from docling.chunking import HybridChunker

document_store = MilvusDocumentStore(
    connection_args={"uri": MILVUS_URI},
    drop_old=True,
    text_field="txt",  # во избежание конфликта с одноимённым полем в метаданных
)

idx_pipe = Pipeline()
idx_pipe.add_component(
    "converter",
    DoclingConverter(
        export_type=EXPORT_TYPE,
        chunker=HybridChunker(tokenizer=EMBED_MODEL_ID),
    ),
)
idx_pipe.add_component(
    "embedder",
    SentenceTransformersDocumentEmbedder(model=EMBED_MODEL_ID),
)
idx_pipe.add_component("writer", DocumentWriter(document_store=document_store))

if EXPORT_TYPE == ExportType.DOC_CHUNKS:
    idx_pipe.connect("converter", "embedder")
elif EXPORT_TYPE == ExportType.MARKDOWN:
    idx_pipe.add_component(
        "splitter",
        DocumentSplitter(split_by="sentence", split_length=1),
    )
    idx_pipe.connect("converter.documents", "splitter.documents")
    idx_pipe.connect("splitter.documents", "embedder.documents")
else:
    raise ValueError(f"Unexpected export type: {EXPORT_TYPE}")

idx_pipe.connect("embedder", "writer")
idx_pipe.run({"converter": {"paths": PATHS}})
```

Что происходит:

- `MilvusDocumentStore` создаёт/открывает локальную БД; `drop_old=True` очищает коллекцию перед загрузкой; `text_field="txt"` переименовывает поле с текстом, чтобы оно не конфликтовало с одноимённым полем в метаданных Docling.
- `DoclingConverter` с `DOC_CHUNKS` сразу возвращает много чанков — поэтому его можно соединить с эмбеддером напрямую (`connect("converter", "embedder")` — неявные порты `documents → documents`).
- В режиме `MARKDOWN` получается **один документ на файл**, поэтому вставляется `DocumentSplitter(split_by="sentence", split_length=1)` — по одному предложению на документ. Явные порты здесь нужны, чтобы не было неоднозначности.
- `SentenceTransformersDocumentEmbedder` записывает вектор прямо в `Document.embedding`.
- `DocumentWriter` пишет документы в store; результат выполнения: `{'writer': {'documents_written': 54}}` — 54 чанка попало в БД.
- В выводе ноутбука есть warning `Token indices sequence length is longer ... (1041 > 512)` — часть чанка всё равно длиннее лимита модели; для продакшена стоит проверить настройки чанкера/модели.

---

## 8. RAG pipeline: разбор по строкам

```python
from haystack.components.builders import AnswerBuilder
from haystack.components.builders.prompt_builder import PromptBuilder
from haystack.components.generators import HuggingFaceAPIGenerator
from haystack.utils import Secret

prompt_template = """
    Given these documents, answer the question.
    Documents:
    {% for doc in documents %}
        {{ doc.content }}
    {% endfor %}
    Question: {{query}}
    Answer:
    """

rag_pipe = Pipeline()
rag_pipe.add_component("embedder", SentenceTransformersTextEmbedder(model=EMBED_MODEL_ID))
rag_pipe.add_component(
    "retriever",
    MilvusEmbeddingRetriever(document_store=document_store, top_k=TOP_K),
)
rag_pipe.add_component("prompt_builder", PromptBuilder(template=prompt_template))
rag_pipe.add_component(
    "llm",
    HuggingFaceAPIGenerator(
        api_type="serverless_inference_api",
        api_params={"model": GENERATION_MODEL_ID},
        token=Secret.from_token(HF_TOKEN) if HF_TOKEN else None,
    ),
)
rag_pipe.add_component("answer_builder", AnswerBuilder())

rag_pipe.connect("embedder.embedding", "retriever")
rag_pipe.connect("retriever", "prompt_builder.documents")
rag_pipe.connect("prompt_builder", "llm")
rag_pipe.connect("llm.replies", "answer_builder.replies")
rag_pipe.connect("llm.meta", "answer_builder.meta")
rag_pipe.connect("retriever", "answer_builder.documents")

rag_res = rag_pipe.run(
    {
        "embedder": {"text": QUESTION},
        "prompt_builder": {"query": QUESTION},
        "answer_builder": {"query": QUESTION},
    }
)
```

Граф:

```
embedder.text ──> embedder.embedding ──> retriever(query_embedding)
                                            │
                     ┌──────────────────────┴──────────────────────┐
                     ▼                                             ▼
       prompt_builder.documents                        answer_builder.documents
                     │
       prompt_builder.prompt ──> llm.prompt ──> llm.replies ──> answer_builder.replies
                                                  llm.meta ────> answer_builder.meta
```

Пояснения:

- `PromptBuilder` использует Jinja2: цикл `{% for doc in documents %}` вставляет тексты найденных чанков, `{{ query }}` — вопрос. Порт `documents` у PromptBuilder вариадический, поэтому к нему можно подключать несколько ретриверов.
- `SentenceTransformersTextEmbedder` — та же модель, что и при индексации (иначе векторы несовместимы).
- `MilvusEmbeddingRetriever` возвращает 3 ближайших `Document`.
- `HuggingFaceAPIGenerator` — обычный text-генератор; `Secret` предотвращает случайную утечку токена в сериализованном графе.
- `AnswerBuilder` собирает из ответов LLM, метаданных, найденных документов и вопроса объекты `Answer` с полями `.data` (текст) и `.documents` (источники). Поэтому `retriever` подключён и к промпту, и к сборщику ответов.
- Три входа в `run()` — следствие отсутствия глобальных данных: вопрос нужен сразу в трёх местах.

### 8.1. Как читается grounding

```python
from docling.chunking import DocChunk

doc_chunk = DocChunk.model_validate(source.meta["dl_meta"])
doc_chunk.text                                   # текст чанка
doc_chunk.meta.origin.filename                   # исходный файл
doc_chunk.meta.headings                          # раздел, например "3.2 AI models"
bbox = doc_chunk.meta.doc_items[0].prov[0].bbox
doc_chunk.meta.doc_items[0].prov[0].page_no      # номер страницы
```

`dl_meta` — это сериализованный `DocChunk`, который `meta_extractor` `DoclingConverter` положил в метаданные Haystack `Document`. Именно он позволяет показать: «ответ найден на странице 3, в разделе 3.2, в прямоугольнике с координатами …». В режиме `MARKDOWN` такого нет — печатается только `source.content`.

Пример вывода из ноутбука:

```
Answer: The main AI models in Docling are a layout analysis model and TableFormer...
Sources:
- text: 'As part of Docling, we initially release two highly capable AI models...'
  file: 2408.09869v5.pdf
  section: 3.2 AI models
  page: 3, bounding box: [107, 406, 504, 330]
```

---

## 9. Как применить к текущему Telegram-агенту

В репозитории уже есть (`haystack_agent.py`):

- `Agent` с инструментами — `haystack_agent.py:69`;
- `state_schema={"image_url": ...}`, `max_agent_steps=5`, `raise_on_tool_invocation_failure=False` — `haystack_agent.py:77-79`;
- векторная память пользователя в Pinecone: `remember()` — `haystack_agent.py:153`, `recall()` — `haystack_agent.py:179`;
- тулзы `@tool` и `ComponentTool(SerperDevWebSearch)` — `agent_tools.py:95`, `agent_tools.py:175`.

Возможные варианты интеграции Docling:

### Вариант A. Offline-индексация документов в Pinecone

Отдельный скрипт, запускаемый вручную:

```
DoclingConverter(DOC_CHUNKS, HybridChunker(tokenizer=...))
    → OpenAIDocumentEmbedder(model="text-embedding-3-small")
    → DocumentWriter(PineconeDocumentStore(index=..., namespace="docs"))
```

Важно:

- индекс в `haystack_agent.py:29` рассчитан на 1536 измерений (`text-embedding-3-small`), поэтому писать туда векторы MiniLM (384) нельзя;
- для OpenAI-токенайзера нужен `docling-core[chunking-openai]` и `HybridChunker` из `docling_core`;
- документы лучше держать в отдельном namespace, чтобы не смешивать их с `user_<id>` памятью;
- конвертацию Docling нужно делать один раз, а не на каждый запрос.

### Вариант B. Поиск по документам как инструмент агента

Собрать query-пайплайн `OpenAITextEmbedder → PineconeEmbeddingRetriever` и обернуть его в `PipelineTool(name="search_docs", input_mapping=..., output_mapping=...)`, затем добавить в `tools` агента. Тогда LLM сама решит, когда обратиться к документам. Это тот же приём, что в [туториале Haystack №43](https://haystack.deepset.ai/tutorials/43_building_a_tool_calling_agent) — только вместо поискового пайплайна будет поиск по вашим чанкам.

### Вариант C. Минимальный путь

Расширить `recall()` (`haystack_agent.py:179`) вторым поиском по namespace документов и подмешивать найденные куски в уже существующий шаблон `{{memory}}` системного промпта (`haystack_agent.py:35-47`). Проще, но модель не сама выбирает момент поиска.

Осторожно:

- `SYSTEM_PROMPT` — Jinja2-шаблон: вставляемые тексты документов нужно экранировать и ограничивать по длине;
- `max_agent_steps=5` может не хватить на цепочку «поиск → уточнение → ответ»;
- режим `MARKDOWN` даёт более дешёвую индексацию, но теряет page/bbox-grounding;
- `drop_old=True` в проде означает полную перезапись коллекции — для инкрементального обновления нужна другая стратегия (`DuplicatePolicy`, фильтры по метаданным).

---

## 10. Краткий глоссарий

| Термин | Смысл |
| --- | --- |
| `Document` | Основная единица данных Haystack: `content` + `meta` (+ `embedding`) |
| `Component` | Переиспользуемый блок с объявленными входами/выходами и методом `run()` |
| `Pipeline` | Граф компонентов с типизированными связями |
| `Socket` | Именованный вход/выход компонента; проверяется при `connect()` |
| `DoclingDocument` | Структурированное представление документа внутри Docling |
| `Chunk` | Фрагмент документа с текстом и метаданными (в т.ч. provenance) |
| `Grounding` | Привязка ответа к конкретному месту в исходном документе |
| `Retriever` | Компонент поиска ближайших векторов в хранилище |
| `Embedder` | Компонент, превращающий текст в вектор |
| `AnswerBuilder` | Сборщик финальных объектов `Answer` из ответов LLM и источников |
| `Agent` | Компонент с циклом LLM ↔ инструменты до выполнения условия выхода |
| `PipelineTool` | Обёртка целого пайплайна в инструмент, вызываемый LLM |

## 11. Ссылки

- [RAG with Haystack (актуальная страница)](https://docling-project.github.io/docling/_generated/examples/rag_haystack/)
- [Исходный ноутбук на GitHub](https://github.com/docling-project/docling/blob/main/docs/examples/rag_haystack.ipynb)
- [Integration: Docling — Haystack docs](https://haystack.deepset.ai/integrations/docling)
- [Haystack: Pipelines](https://docs.haystack.deepset.ai/docs/pipelines)
- [Haystack: Tutorial 43 — Build a Tool-Calling Agent](https://haystack.deepset.ai/tutorials/43_building_a_tool_calling_agent)
- [Docling: Chunking](https://docling-project.github.io/docling/concepts/chunking/)
- [Docling: Haystack integration](https://docling-project.github.io/docling/integrations/haystack/)
