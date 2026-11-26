from collections import defaultdict, deque
from types import SimpleNamespace

import pytest
from haystack.dataclasses import ChatMessage

from haystack_agent import HISTORY_LIMIT, PersonalAssistant

ENV_VARS = (
    "TELEGRAM_BOT_TOKEN",
    "PROXYAPI_API_KEY",
    "PROXYAPI_BASE_URL",
    "OPENAI_MODEL",
    "PINECONE_API_KEY",
    "PINECONE_HAYSTACK_INDEX_NAME",
    "PINECONE_DIMENSION",
    "PINECONE_METRIC",
    "PINECONE_CLOUD",
    "PINECONE_REGION",
    "PINECONE_INDEX_READY_TIMEOUT",
    "SERPERDEV_API_KEY",
)


class FakeDocumentEmbedder:
    def __init__(self) -> None:
        self.calls: list[list] = []

    def run(self, documents):
        self.calls.append(documents)
        return {"documents": documents}


class FakeTextEmbedder:
    def __init__(self, embedding=None) -> None:
        self.calls: list[str] = []
        self.embedding = embedding or [0.1, 0.2, 0.3]

    def run(self, text):
        self.calls.append(text)
        return {"embedding": self.embedding}


class FakeAgent:
    def __init__(self, result=None) -> None:
        self.calls: list[dict] = []
        self.result = result or {
            "last_message": ChatMessage.from_assistant("Ответ"),
            "image_url": None,
        }

    def run(self, **kwargs):
        self.calls.append(kwargs)
        return self.result


class FakeStore:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.documents: list = []

    def write_documents(self, documents, policy):
        self.documents.extend(documents)
        return len(documents)


class FakeRetriever:
    def __init__(self, documents=None, document_store=None, top_k=None) -> None:
        self.documents = [] if documents is None else documents
        self.document_store = document_store
        self.top_k = top_k
        self.calls: list[list[float]] = []

    def run(self, query_embedding):
        self.calls.append(query_embedding)
        return {"documents": list(self.documents)}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("haystack_agent.load_dotenv", lambda: None)


@pytest.fixture
def assistant_harness(monkeypatch):
    monkeypatch.setattr("haystack_agent.PineconeDocumentStore", FakeStore)
    monkeypatch.setattr(
        "haystack_agent.PineconeEmbeddingRetriever",
        lambda document_store=None, top_k=None: FakeRetriever(
            document_store=document_store, top_k=top_k
        ),
    )
    assistant = PersonalAssistant.__new__(PersonalAssistant)
    assistant.index_name = "test-index"
    assistant.dimension = 1536
    assistant.metric = "cosine"
    assistant.cloud = "aws"
    assistant.region = "us-east-1"
    assistant.stores = {}
    assistant.retrievers = {}
    assistant.histories = defaultdict(lambda: deque(maxlen=HISTORY_LIMIT))
    assistant.document_embedder = FakeDocumentEmbedder()
    assistant.text_embedder = FakeTextEmbedder()
    assistant.agent = FakeAgent()
    return assistant


@pytest.fixture
def telegram_message():
    def make(text="Привет", chat_id=77, user_id=42, username="tester", first_name="Test"):
        return SimpleNamespace(
            text=text,
            chat=SimpleNamespace(id=chat_id),
            from_user=SimpleNamespace(
                id=user_id, username=username, first_name=first_name
            ),
        )

    return make
