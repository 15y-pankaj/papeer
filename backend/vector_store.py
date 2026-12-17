import os
import hashlib
from typing import Any

from dotenv import load_dotenv
from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_classic.storage import LocalFileStore
from langchain_cohere import CohereRerank
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pinecone import NotFoundError, Pinecone, ServerlessSpec

load_dotenv()

# ── Config ───────────────────────────────────────────────────────────────────

EMBEDDING_DIM = 1536
PINECONE_METRIC = "cosine"
PINECONE_CLOUD = "aws"
PINECONE_REGION = "us-east-1"

# ── Singletons ────────────────────────────────────────────────────────────────

base_embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-2",
    output_dimensionality=EMBEDDING_DIM,
)
embedding_file_store = LocalFileStore("./embedding_cache/")
embeddings = CacheBackedEmbeddings.from_bytes_store(
    base_embeddings,
    embedding_file_store,
    namespace=base_embeddings.model,
    query_embedding_cache=True,
    key_encoder="blake2b",
)

pinecone = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
pinecone_index_name = os.environ["PINECONE_INDEX_NAME"]


def _ensure_index() -> None:
    existing_names = {
        index["name"] if isinstance(index, dict) else index.name
        for index in pinecone.list_indexes()
    }
    if pinecone_index_name not in existing_names:
        pinecone.create_index(
            name=pinecone_index_name,
            dimension=EMBEDDING_DIM,
            metric=PINECONE_METRIC,
            spec=ServerlessSpec(
                cloud=PINECONE_CLOUD,
                region=PINECONE_REGION,
            ),
            timeout=300,
        )
        return

    description = pinecone.describe_index(pinecone_index_name)
    if isinstance(description, dict):
        description_dimension = description.get("dimension")
        description_metric = description.get("metric")
        description_schema = description.get("schema")
        description_embed = description.get("embed")
    else:
        description_dimension = getattr(description, "dimension", None)
        description_metric = getattr(description, "metric", None)
        description_schema = getattr(description, "schema", None)
        description_embed = getattr(description, "embed", None)

    if isinstance(description_schema, dict):
        schema_fields = description_schema.get("fields") or {}
    else:
        schema_fields = getattr(description_schema, "fields", None) or {}
    schema_keys = set(schema_fields) if hasattr(schema_fields, "__iter__") else set()
    has_integrated_schema = bool(description_embed) or bool(
        schema_keys - {"_sparse_values", "_values"}
    )
    if has_integrated_schema:
        raise RuntimeError(
            f"Pinecone index {pinecone_index_name!r} uses an integrated schema. "
            "The application requires a plain vector index; refusing to replace "
            "the existing index automatically."
        )
    if description_dimension != EMBEDDING_DIM or description_metric != PINECONE_METRIC:
        raise RuntimeError(
            "Pinecone index configuration does not match the embedding model "
            f"(expected dimension={EMBEDDING_DIM}, metric={PINECONE_METRIC}; "
            f"got dimension={description_dimension}, metric={description_metric})."
        )


_ensure_index()
pinecone_index = pinecone.Index(pinecone_index_name)


# ── Collection ───────────────────────────────────────────────────────────────

def get_collection_name(session_id: str) -> str:
    return f"papeer_{session_id.replace('-', '_')}"


def get_namespace_name(session_id: str) -> str:
    return get_collection_name(session_id)


def _metadata_for_pinecone(metadata: dict) -> dict:
    result: dict = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            result[key] = value
        elif isinstance(value, (list, tuple)):
            flattened = [item for item in value if isinstance(item, (str, int, float, bool))]
            if flattened:
                result[key] = flattened
    return result


def _document_id(doc: Document, position: int) -> str:
    source = str(doc.metadata.get("title", doc.metadata.get("source", "")))
    page = doc.metadata.get("page", "")
    start = doc.metadata.get("start_index", position)
    digest = hashlib.sha256(
        f"{source}|{page}|{start}|{doc.page_content}".encode("utf-8")
    ).hexdigest()
    return digest


# ── Public API ───────────────────────────────────────────────────────────────

def add_paper(docs: list[Document], session_id: str) -> None:
    if not docs:
        return
    namespace = get_namespace_name(session_id)
    vectors = []
    document_vectors = embeddings.embed_documents(
        [document.page_content for document in docs]
    )
    if len(document_vectors) != len(docs):
        raise RuntimeError(
            "Embedding provider returned a different number of vectors than documents."
        )
    for position, (document, vector) in enumerate(zip(docs, document_vectors)):
        metadata = _metadata_for_pinecone(document.metadata)
        metadata["text"] = document.page_content
        vectors.append(
            {
                "id": _document_id(document, position),
                "values": vector,
                "metadata": metadata,
            }
        )
    for offset in range(0, len(vectors), 100):
        pinecone_index.upsert(
            vectors=vectors[offset:offset + 100],
            namespace=namespace,
        )


def list_papers(session_id: str) -> list[str]:
    namespace = get_namespace_name(session_id)
    seen: set[str] = set()
    titles: list[str] = []
    listed = pinecone_index.list(namespace=namespace)

    ids_batch: list[str] = []
    for item in listed:
        if isinstance(item, str):
            ids_batch.append(item)
        elif isinstance(item, (list, tuple, set)):
            ids_batch.extend(str(vector_id) for vector_id in item)
        else:
            page_vectors = getattr(item, "vectors", None)
            if page_vectors is not None:
                for vector_id in page_vectors:
                    if isinstance(vector_id, str):
                        ids_batch.append(vector_id)
                    else:
                        id_value = getattr(vector_id, "id", None)
                        if id_value:
                            ids_batch.append(str(id_value))
            elif isinstance(item, dict):
                page_vectors = item.get("vectors", [])
                for vector_id in page_vectors:
                    if isinstance(vector_id, str):
                        ids_batch.append(vector_id)
                    elif isinstance(vector_id, dict):
                        id_value = vector_id.get("id")
                        if id_value:
                            ids_batch.append(str(id_value))
        if len(ids_batch) >= 100:
            records = pinecone_index.fetch(ids=ids_batch, namespace=namespace)
            vectors = getattr(records, "vectors", None) or (
                records.get("vectors", {}) if isinstance(records, dict) else {}
            )
            for vector in vectors.values():
                metadata = getattr(vector, "metadata", None)
                if metadata is None and isinstance(vector, dict):
                    metadata = vector.get("metadata")
                title = (metadata or {}).get("title")
                if title and title not in seen:
                    seen.add(title)
                    titles.append(title)
            ids_batch = []

    if ids_batch:
        records = pinecone_index.fetch(ids=ids_batch, namespace=namespace)
        vectors = getattr(records, "vectors", None) or (
            records.get("vectors", {}) if isinstance(records, dict) else {}
        )
        for vector in vectors.values():
            metadata = getattr(vector, "metadata", None)
            if metadata is None and isinstance(vector, dict):
                metadata = vector.get("metadata")
            title = (metadata or {}).get("title")
            if title and title not in seen:
                seen.add(title)
                titles.append(title)
    return titles


def delete_papers(session_id: str) -> None:
    namespace = get_namespace_name(session_id)
    try:
        pinecone_index.delete(delete_all=True, namespace=namespace)
    except NotFoundError as exc:
        if (
            not isinstance(exc.body, dict)
            or exc.body.get("message") != "Namespace not found"
        ):
            raise


def delete_namespace(session_id: str) -> None:
    delete_papers(session_id)


def snapshot_namespace(session_id: str) -> list[dict[str, Any]]:
    namespace = get_namespace_name(session_id)
    vector_ids = [
        vector.id
        for page in pinecone_index.list(namespace=namespace)
        for vector in page.vectors
    ]
    snapshot: list[dict[str, Any]] = []
    for offset in range(0, len(vector_ids), 100):
        ids = vector_ids[offset:offset + 100]
        response = pinecone_index.fetch(ids=ids, namespace=namespace)
        vectors = response.vectors
        missing_ids = set(ids) - set(vectors)
        if missing_ids:
            raise RuntimeError(
                f"Could not back up {len(missing_ids)} vector(s) in namespace "
                f"{namespace!r}."
            )
        for vector_id in ids:
            vector = vectors[vector_id]
            if vector.values is None:
                raise RuntimeError(
                    f"Could not back up vector values in namespace {namespace!r}."
                )
            snapshot.append(
                {
                    "id": vector_id,
                    "values": list(vector.values),
                    "metadata": dict(vector.metadata or {}),
                }
            )
    return snapshot


def restore_namespace(session_id: str, vectors: list[dict[str, Any]]) -> None:
    namespace = get_namespace_name(session_id)
    for offset in range(0, len(vectors), 100):
        pinecone_index.upsert(
            vectors=vectors[offset:offset + 100],
            namespace=namespace,
        )


def search(query: str, session_id: str, k: int = 4) -> list[Document]:
    namespace = get_namespace_name(session_id)
    query_vector = embeddings.embed_query(query)
    response = pinecone_index.query(
        vector=query_vector,
        top_k=k,
        namespace=namespace,
        include_metadata=True,
    )
    matches = getattr(response, "matches", None)
    if matches is None and isinstance(response, dict):
        matches = response.get("matches", [])
    documents: list[Document] = []
    for match in matches or []:
        metadata = getattr(match, "metadata", None)
        if metadata is None and isinstance(match, dict):
            metadata = match.get("metadata")
        metadata = dict(metadata or {})
        text = str(metadata.pop("text", ""))
        if text:
            documents.append(Document(page_content=text, metadata=metadata))
    if not documents:
        return documents
    if not os.getenv("COHERE_API_KEY"):
        raise RuntimeError(
            "COHERE_API_KEY must be configured to rerank retrieved documents."
        )
    reranker = CohereRerank(model="rerank-english-v3.0", top_n=k)
    return list(reranker.compress_documents(documents, query))