from __future__ import annotations

import argparse
import sys
from typing import Any

from pinecone_manager import PineconeManager

TEST_ID = "__connection_check__"
TEST_SOURCE = "pinecone_connection_check"


def as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return dict(to_dict())
    return {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Проверка подключения к Pinecone и поиска через PineconeManager"
    )
    parser.add_argument("--namespace", default="connection_check")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--text", default="проверка подключения к Pinecone")
    parser.add_argument(
        "--read-only",
        action="store_true",
        help="не записывать временную запись для проверки поиска",
    )
    return parser.parse_args()


def print_matches(label: str, matches: list[dict[str, Any]]) -> None:
    print(f"{label}: {len(matches)} matches")
    for match in matches:
        preview = (match.get("metadata") or {}).get("text")
        suffix = f" text={preview[:60]!r}" if isinstance(preview, str) else ""
        print(f"  {match['id']} score={match['score']}{suffix}")


def main() -> int:
    args = parse_args()

    try:
        manager = PineconeManager(create_index_if_missing=False)
        mode = "documents" if manager.uses_document_schema else "vectors"
        print(f"index: {manager.index_name}, mode: {mode}")
        print(
            f"metric: {manager.metric}, dimension: {manager.dimension}, "
            f"model: {manager.embedding_model}, text_field: {manager.text_field}"
        )

        description_obj = manager._pc.describe_index(manager.index_name)
        description = as_dict(description_obj)
        status_obj = description.get("status") or getattr(description_obj, "status", None)
        status = as_dict(status_obj)
        ready = status.get("ready")
        if ready is None:
            ready = getattr(status_obj, "ready", None)
        print(
            f"index ready: {ready}, "
            f"host: {description.get('host') or getattr(description_obj, 'host', '')}"
        )
        if not ready:
            raise RuntimeError("индекс не готов")

        stats = as_dict(manager.index.describe_index_stats())
        namespaces = as_dict(stats.get("namespaces"))
        print(f"vectors in index: {stats.get('total_vector_count', 'unknown')}")
        print(f"namespaces: {list(namespaces)}")

        vector = [0.01] * manager.dimension

        if manager.uses_document_schema and not manager.dense_vector_field:
            print("vector search: skipped (document schema without dense_vector field)")
        else:
            matches = manager.query_by_vector(
                vector,
                top_k=args.top_k,
                namespace=args.namespace,
            )
            print_matches("vector search", matches)

        text_matches = manager.query_by_text(
            args.text,
            top_k=args.top_k,
            namespace=args.namespace,
        )
        print_matches("text search", text_matches)
        if not text_matches:
            print("warning: text search returned no matches")

        if not args.read_only:
            manager.upsert_documents(
                [
                    {
                        "text": args.text,
                        "title": "connection check",
                        "source": TEST_SOURCE,
                    }
                ],
                ids=[TEST_ID],
                namespace=args.namespace,
            )
            try:
                if manager.uses_document_schema:
                    found = manager.query_by_text(
                        args.text,
                        top_k=1,
                        namespace=args.namespace,
                        filter={"source": TEST_SOURCE},
                    )
                else:
                    found = manager.query_by_vector(
                        vector,
                        top_k=1,
                        namespace=args.namespace,
                        filter={"source": TEST_SOURCE},
                    )
                if not found or found[0]["id"] != TEST_ID:
                    raise RuntimeError("тестовая запись не найдена после записи")
                print(f"write + search: OK, id={found[0]['id']}, score={found[0]['score']}")
            finally:
                manager.delete_by_ids([TEST_ID], namespace=args.namespace)
                print("тестовая запись удалена")

        print("CHECK OK")
        return 0
    except Exception as error:
        print(f"CHECK FAILED: {type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
