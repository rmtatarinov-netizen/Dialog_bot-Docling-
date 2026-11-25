from __future__ import annotations

import logging  # журналирование операций с индексом
import os  # чтение настроек из переменных окружения
import time  # ожидание готовности индекса
import uuid  # генерация ID для новых записей
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import pinecone  # клиент векторной базы данных
from dotenv import load_dotenv  # загрузка переменных из .env
from openai import OpenAI  # клиент для получения эмбеддингов через ProxyAPI

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"  # модель эмбеддингов по умолчанию
DEFAULT_DIMENSION = 1536  # размерность векторов этой модели
DEFAULT_METRIC = "cosine"  # метрика сходства по умолчанию
DEFAULT_CLOUD = "aws"  # облако для серверлесс-индекса
DEFAULT_REGION = "us-east-1"  # регион для серверлесс-индекса
DEFAULT_INDEX_READY_TIMEOUT = 60.0  # сколько секунд ждать готовности индекса
DEFAULT_BATCH_SIZE = 100  # размер батча для upsert
EMBEDDING_BATCH_SIZE = 64  # размер батча для запроса эмбеддингов
SIMILARITY_THRESHOLD = 0.72  # граница: score >= порог — дубликат; перефразы дают ~0.75

VectorRecord = tuple[str, Sequence[float], Mapping[str, Any]]  # (id, вектор, метаданные)


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)  # берём значение из окружения
    return int(value) if value else default  # пустое значение заменяем дефолтом


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)  # берём значение из окружения
    return float(value) if value else default  # пустое значение заменяем дефолтом


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):  # SDK иногда возвращает обычный dict
        return dict(value)
    to_dict = getattr(value, "to_dict", None)  # у объектов SDK может быть метод to_dict
    if callable(to_dict):
        return dict(to_dict())
    return {  # иначе собираем словарь из известных атрибутов вручную
        key: getattr(value, key)
        for key in ("id", "score", "metadata", "values")
        if hasattr(value, key)
    }


class PineconeManager:  # единая точка работы с индексом: запись, чтение и дедупликация
    def __init__(
        self,
        api_key: str | None = None,
        index_name: str | None = None,
        namespace: str | None = None,
        embedding_model: str | None = None,
        openai_api_key: str | None = None,
        openai_base_url: str | None = None,
        dimension: int | None = None,
        metric: str | None = None,
        cloud: str | None = None,
        region: str | None = None,
        index_ready_timeout: float | None = None,
        create_index_if_missing: bool = True,
    ) -> None:
        load_dotenv()  # подгружаем .env, чтобы переменные были доступны через os.getenv

        self.api_key = api_key or os.getenv("PINECONE_API_KEY")  # аргумент важнее окружения
        if not self.api_key:
            raise ValueError("PINECONE_API_KEY is not set")  # без ключа подключение невозможно

        self.index_name = index_name or os.getenv("PINECONE_INDEX_NAME")
        if not self.index_name:
            raise ValueError("PINECONE_INDEX_NAME is not set")

        self.namespace = (
            namespace if namespace is not None else os.getenv("PINECONE_NAMESPACE", "")
        )  # пустая строка — namespace по умолчанию в Pinecone
        self.embedding_model = embedding_model or DEFAULT_EMBEDDING_MODEL
        self.dimension = (
            dimension if dimension is not None else _env_int("PINECONE_DIMENSION", DEFAULT_DIMENSION)
        )
        self.metric = metric or os.getenv("PINECONE_METRIC") or DEFAULT_METRIC
        self.cloud = cloud or os.getenv("PINECONE_CLOUD") or DEFAULT_CLOUD
        self.region = region or os.getenv("PINECONE_REGION") or DEFAULT_REGION
        self.index_ready_timeout = (
            index_ready_timeout
            if index_ready_timeout is not None
            else _env_float("PINECONE_INDEX_READY_TIMEOUT", DEFAULT_INDEX_READY_TIMEOUT)
        )

        self._openai_api_key = openai_api_key or os.getenv("PROXYAPI_API_KEY")
        self._openai_base_url = openai_base_url or os.getenv("PROXYAPI_BASE_URL")
        self._openai_client: OpenAI | None = None  # клиент создаётся лениво, при первом эмбеддинге

        self._pc = pinecone.Pinecone(api_key=self.api_key)  # клиент Pinecone
        self._ensure_index(create_index_if_missing)  # создать индекс при необходимости и дождаться его
        self.index = self._pc.Index(self.index_name)  # объект индекса для операций записи/чтения
        self._document_schema = self._detect_document_schema()  # определяем тип индекса: vectors или documents
        logger.info(
            "Manager ready: index=%s namespace=%r metric=%s model=%s",
            self.index_name,
            self.namespace,
            self.metric,
            self.embedding_model,
        )

    def _ensure_index(self, create: bool) -> None:
        if self.index_name not in self._pc.list_indexes().names():  # проверяем, есть ли индекс
            if not create:
                raise ValueError(f"Index {self.index_name!r} does not exist")  # создавать запрещено

            logger.info(
                "Creating index=%s dimension=%s metric=%s cloud=%s region=%s",
                self.index_name,
                self.dimension,
                self.metric,
                self.cloud,
                self.region,
            )
            self._pc.create_index(  # создаём серверлесс-индекс с заданными параметрами
                name=self.index_name,
                dimension=self.dimension,
                metric=self.metric,
                spec=pinecone.ServerlessSpec(cloud=self.cloud, region=self.region),
            )

            deadline = time.monotonic() + self.index_ready_timeout  # момент, когда ждать перестанем
            while True:
                description = self._pc.describe_index(self.index_name)  # запрашиваем статус
                status = (
                    description.get("status")
                    if isinstance(description, Mapping)
                    else getattr(description, "status", None)
                )  # статус может быть dict или объектом SDK
                ready = (
                    _as_dict(status).get("ready")
                    if isinstance(status, Mapping)
                    else getattr(status, "ready", False)
                )  # флаг готовности индекса
                if ready:
                    logger.info("Index %s is ready", self.index_name)
                    return  # индекс готов, можно работать
                if time.monotonic() >= deadline:
                    logger.error("Timed out waiting for index %s", self.index_name)
                    raise TimeoutError(  # время ожидания истекло
                        f"Index {self.index_name!r} was not ready within "
                        f"{self.index_ready_timeout} seconds"
                    )
                time.sleep(1)  # повторяем проверку через секунду

    def _resolve_namespace(self, namespace: str | None) -> str:
        return self.namespace if namespace is None else namespace  # None означает namespace экземпляра

    def _detect_document_schema(self) -> dict[str, Any] | None:
        description = self._pc.describe_index(self.index_name)  # схема хранится в описании индекса
        data = _as_dict(description)
        schema = data.get("schema")
        if not isinstance(schema, Mapping) or not schema.get("fields"):
            return None  # обычный индекс — работаем через vectors API

        fields = dict(schema["fields"])
        embedded = [
            name
            for name, config in fields.items()
            if isinstance(config, Mapping) and (config.get("embed") or config.get("sparse_embed"))
        ]  # строковые поля, которые Pinecone эмбеддит сам
        dense = [
            name
            for name, config in fields.items()
            if isinstance(config, Mapping) and config.get("type") == "dense_vector"
        ]  # поля для поиска готовым вектором
        strings = [
            name
            for name, config in fields.items()
            if isinstance(config, Mapping) and config.get("type") == "string"
        ]
        text_field = embedded[0] if embedded else (strings[0] if strings else None)
        info: dict[str, Any] = {
            "fields": fields,
            "text_field": text_field or "text",
            "embedded_field": embedded[0] if embedded else None,
            "dense_field": dense[0] if dense else None,
            "all_fields": list(fields),
        }
        logger.info("Document schema detected: text_field=%s", info["text_field"])
        return info

    @property
    def uses_document_schema(self) -> bool:
        return self._document_schema is not None  # индекс документов требует documents API

    @property
    def dense_vector_field(self) -> str | None:
        return self._document_schema["dense_field"] if self._document_schema else None

    @property
    def text_field(self) -> str | None:
        return self._document_schema["text_field"] if self._document_schema else None

    def _build_document(self, record_id: str, text: str, metadata: Mapping[str, Any]) -> dict[str, Any]:
        text_field = self._document_schema["text_field"]  # поле, которое эмбеддит сервер
        document: dict[str, Any] = {"_id": record_id, text_field: text}
        for key, value in metadata.items():  # остальные метаданные уходят отдельными полями
            if key in ("text", "metadata", text_field):
                continue
            document[key] = value
        return document

    def _normalize_document_matches(self, matches: Sequence[Any]) -> list[dict[str, Any]]:
        text_field = self._document_schema["text_field"]
        normalized: list[dict[str, Any]] = []
        for item in matches:  # Document.from SDK превращаем в привычный формат менеджера
            data = _as_dict(item)
            metadata = {key: value for key, value in data.items() if key not in ("_id", "_score")}
            text = metadata.get(text_field)
            if isinstance(text, str) and "text" not in metadata:
                metadata["text"] = text
            normalized.append(
                {
                    "id": data.get("_id"),
                    "score": data.get("_score"),
                    "metadata": metadata,
                    "values": [],
                }
            )
        return normalized

    def _get_openai_client(self) -> OpenAI:
        if self._openai_client is None:  # создаём только один раз
            if not self._openai_api_key or not self._openai_base_url:
                raise ValueError("PROXYAPI_API_KEY and PROXYAPI_BASE_URL must be set for embeddings")
            self._openai_client = OpenAI(  # OpenAI-совместимый клиент с адресом ProxyAPI
                api_key=self._openai_api_key,
                base_url=self._openai_base_url,
            )
        return self._openai_client  # переиспользуем уже созданный клиент

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        client = self._get_openai_client()
        logger.debug("Requesting embeddings for %d texts with model=%s", len(texts), self.embedding_model)
        embeddings: list[list[float]] = []
        for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):  # разбиваем на батчи
            batch = list(texts[start : start + EMBEDDING_BATCH_SIZE])
            response = client.embeddings.create(model=self.embedding_model, input=batch)
            items = sorted(response.data, key=lambda item: getattr(item, "index", 0))  # восстанавливаем порядок
            embeddings.extend([list(item.embedding) for item in items])  # собираем вектора батча
        return embeddings

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]  # эмбеддинг одного текста (поискового запроса)

    @staticmethod
    def _normalize_record(record: VectorRecord | Mapping[str, Any]) -> dict[str, Any]:
        if isinstance(record, Mapping):  # форма записи: {"id": ..., "values": ..., "metadata": ...}
            data = dict(record)
            if "id" not in data:
                raise ValueError("Vector record must contain 'id'")
            values = data.get("values", data.get("vector"))  # допустимы оба названия поля
            if values is None:
                raise ValueError("Vector record must contain 'values' or 'vector'")
            return {
                "id": str(data["id"]),
                "values": list(values),
                "metadata": dict(data.get("metadata") or {}),
            }

        record_id, values, metadata = record  # форма записи: кортеж (id, вектор, метаданные)
        return {
            "id": str(record_id),
            "values": list(values),
            "metadata": dict(metadata or {}),
        }

    def upsert_vectors(
        self,
        records: Sequence[VectorRecord | Mapping[str, Any]],
        namespace: str | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> int:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")  # иначе range зациклится

        items = [self._normalize_record(record) for record in records]  # приводим к формату SDK
        target_namespace = self._resolve_namespace(namespace)

        if self._document_schema is not None:  # документы пишем через documents API
            documents: list[dict[str, Any]] = []
            for item in items:
                text = item["metadata"].get("text")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("Document-schema index requires 'text' in record metadata")
                documents.append(self._build_document(item["id"], text, item["metadata"]))
            logger.info("Upserting %d documents into namespace=%r", len(documents), target_namespace)
            for start in range(0, len(documents), batch_size):
                self.index.documents.upsert(
                    namespace=target_namespace,
                    documents=documents[start : start + batch_size],
                )
            return len(documents)

        logger.info("Upserting %d vectors into namespace=%r", len(items), target_namespace)
        for start in range(0, len(items), batch_size):  # отправляем по batch_size записей за раз
            self.index.upsert(vectors=items[start : start + batch_size], namespace=target_namespace)
        return len(items)  # количество записанных векторов

    @staticmethod
    def _document_parts(document: str | Mapping[str, Any], text_key: str, position: int) -> tuple[str, dict[str, Any]]:
        keys = (text_key, "text", "content", "page_content")  # поддерживаемые названия поля с текстом
        if isinstance(document, str):  # просто строка — метаданных нет
            return document, {}

        if isinstance(document, Mapping):
            data = dict(document)
            if "metadata" in data:  # явный словарь метаданных
                metadata = dict(data["metadata"] or {})
                text = next((data[key] for key in keys if key in data), None)
            else:  # плоский словарь: всё, кроме текста, считаем метаданными
                text = next((data[key] for key in keys if key in data), None)
                metadata = {
                    key: value for key, value in data.items() if key not in keys
                }
        else:
            raise TypeError(f"Document at position {position} must be a string or a mapping")

        if not isinstance(text, str) or not text.strip():  # без текста эмбеддинг не получить
            raise ValueError(f"Document at position {position} has no text")
        return text, metadata

    def upsert_documents(
        self,
        documents: Sequence[str | Mapping[str, Any]],
        ids: Sequence[str] | None = None,
        text_key: str = "text",
        namespace: str | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> int:
        if ids is not None and len(ids) != len(documents):
            raise ValueError("ids and documents must have the same length")

        logger.debug("Preparing %d documents for upsert", len(documents))
        pairs = [  # отделяем текст от метаданных для каждого документа
            self._document_parts(document, text_key, position)
            for position, document in enumerate(documents)
        ]
        if self._document_schema is not None:  # сервер сам эмбеддит текст — клиентский эмбеддинг не нужен
            target_namespace = self._resolve_namespace(namespace)
            records_for_documents = [
                self._build_document(
                    str(ids[position]) if ids is not None else str(uuid.uuid4()),
                    text,
                    metadata,
                )
                for position, (text, metadata) in enumerate(pairs)
            ]
            for start in range(0, len(records_for_documents), batch_size):
                self.index.documents.upsert(
                    namespace=target_namespace,
                    documents=records_for_documents[start : start + batch_size],
                )
            return len(records_for_documents)

        vectors = self.embed_documents([text for text, _ in pairs])  # один вызов на все тексты
        records: list[VectorRecord] = [
            (
                str(ids[position]) if ids is not None else str(uuid.uuid4()),  # свой или сгенерированный ID
                vectors[position],
                metadata,
            )
            for position, (_, metadata) in enumerate(pairs)
        ]
        return self.upsert_vectors(records, namespace=namespace, batch_size=batch_size)

    def add_document(
        self,
        text: str,
        metadata: Mapping[str, Any] | None = None,
        id: str | None = None,
        namespace: str | None = None,
    ) -> str:
        record_id = id or str(uuid.uuid4())  # если ID не задан, создаём новый
        document: dict[str, Any] = {"text": text}
        if metadata:
            document["metadata"] = dict(metadata)
        self.upsert_documents([document], ids=[record_id], namespace=namespace)  # записываем один документ
        return record_id

    def add_vector(
        self,
        id: str,
        vector: Sequence[float],
        metadata: Mapping[str, Any] | None = None,
        namespace: str | None = None,
    ) -> str:
        self.upsert_vectors([(str(id), vector, metadata or {})], namespace=namespace)  # вектор без эмбеддинга
        return str(id)

    def remember(
        self,
        text: str,
        metadata: Mapping[str, Any] | None = None,
        id: str | None = None,
        namespace: str | None = None,
        threshold: float | None = None,
        on_duplicate: Literal["skip", "update"] = "skip",
        filter: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if on_duplicate not in ("skip", "update"):  # больше вариантов обработки дубликата нет
            raise ValueError("on_duplicate must be 'skip' or 'update'")

        effective_threshold = SIMILARITY_THRESHOLD if threshold is None else float(threshold)  # глобальная настройка или переопределение
        if not 0.0 <= effective_threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        if self.metric != "cosine":  # порог имеет смысл только для косинусного сходства
            raise ValueError("remember() requires a cosine index")

        if self._document_schema is not None:  # в документном индексе поиск текста делает сервер
            vector: list[float] = []
            matches = self.query_by_text(text, top_k=1, namespace=namespace, filter=filter)
        else:
            vector = self.embed_query(text)  # эмбеддинг нового сообщения
            matches = self.query_by_vector(vector, top_k=1, namespace=namespace, filter=filter)  # ищем ближайший фрагмент
        match = matches[0] if matches else None
        score = match["score"] if match else None  # пусто, если в памяти ещё ничего нет
        logger.debug("Dedup check: score=%s threshold=%s", score, effective_threshold)

        if match is None or score is None or score < effective_threshold:  # низкое сходство — новые данные
            record_id = str(id) if id is not None else str(uuid.uuid4())
            record_metadata = dict(metadata or {})
            record_metadata["text"] = text  # сохраняем исходный текст в метаданных
            self.upsert_vectors([(record_id, vector, record_metadata)], namespace=namespace)
            logger.debug("Created memory record id=%s", record_id)
            return {"action": "created", "id": record_id, "matched_id": None, "score": score}

        matched_id = str(match["id"])  # high similarity: найден дубликат
        if on_duplicate == "skip":
            logger.debug("Skipped duplicate id=%s score=%s", matched_id, score)
            return {"action": "skipped", "id": None, "matched_id": matched_id, "score": score}  # записи нет

        updated_metadata = dict(match.get("metadata") or {})  # режим update: берём старые метаданные
        updated_metadata.update(dict(metadata or {}))  # новые значения перекрывают старые
        updated_metadata["text"] = text  # текст становимся новым
        self.upsert_vectors([(matched_id, vector, updated_metadata)], namespace=namespace)  # перезаписываем тот же слот
        logger.debug("Updated memory record id=%s", matched_id)
        return {"action": "updated", "id": matched_id, "matched_id": matched_id, "score": score}

    def query_by_vector(
        self,
        vector: Sequence[float],
        top_k: int = 10,
        namespace: str | None = None,
        filter: Mapping[str, Any] | None = None,
        include_metadata: bool = True,
        include_values: bool = False,
    ) -> list[dict[str, Any]]:
        if self._document_schema is not None:
            field = self._document_schema["dense_field"]
            if not field:
                raise ValueError(
                    "This index uses a document schema without a dense_vector field; use query_by_text"
                )
            from pinecone.models.documents.score_by import DenseVectorQuery

            response = self.index.documents.search(
                namespace=self._resolve_namespace(namespace),
                top_k=top_k,
                filter=dict(filter) if filter is not None else None,
                include_fields=self._document_schema["all_fields"],
                score_by=[DenseVectorQuery(field=field, values=list(vector))],
            )
            return self._normalize_document_matches(response.matches)

        response = self.index.query(  # поиск ближайших векторов в Pinecone
            vector=list(vector),
            top_k=top_k,
            namespace=self._resolve_namespace(namespace),
            filter=dict(filter) if filter is not None else None,  # фильтр по метаданным
            include_metadata=include_metadata,
            include_values=include_values,
        )
        matches = (
            response.get("matches", [])
            if isinstance(response, Mapping)
            else getattr(response, "matches", [])
        )  # SDK может вернуть dict или объект
        logger.debug("Query returned %d matches in namespace=%r", len(matches), self._resolve_namespace(namespace))
        return [
            {
                "id": match.get("id"),
                "score": match.get("score"),  # косинусное сходство для метрики cosine
                "metadata": match.get("metadata") or {},
                "values": match.get("values") or [],
            }
            for match in (_as_dict(item) for item in matches)  # нормализуем каждый результат
        ]

    def query_by_text(
        self,
        text: str,
        top_k: int = 10,
        namespace: str | None = None,
        filter: Mapping[str, Any] | None = None,
        include_metadata: bool = True,
        include_values: bool = False,
    ) -> list[dict[str, Any]]:
        if self._document_schema is not None:  # поиск по тексту через documents API
            from pinecone.models.documents.score_by import EmbedQuery

            field = self._document_schema["embedded_field"] or self._document_schema["text_field"]
            response = self.index.documents.search(
                namespace=self._resolve_namespace(namespace),
                top_k=top_k,
                filter=dict(filter) if filter is not None else None,
                include_fields=self._document_schema["all_fields"],
                score_by=[EmbedQuery(field=field, query=text)],
            )
            logger.debug(
                "Document search returned %d matches in namespace=%r",
                len(response.matches),
                self._resolve_namespace(namespace),
            )
            return self._normalize_document_matches(response.matches)

        return self.query_by_vector(  # сначала получаем вектор текста, затем ищем по нему
            self.embed_query(text),
            top_k=top_k,
            namespace=namespace,
            filter=filter,
            include_metadata=include_metadata,
            include_values=include_values,
        )

    def delete_by_ids(
        self,
        ids: Sequence[str],
        namespace: str | None = None,
    ) -> None:
        target_namespace = self._resolve_namespace(namespace)
        logger.info("Deleting %d records from namespace=%r", len(ids), target_namespace)
        if self._document_schema is not None:
            self.index.documents.delete(namespace=target_namespace, ids=list(ids))
        else:
            self.index.delete(ids=list(ids), namespace=target_namespace)  # удаление по ID
