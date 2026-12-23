"""The searchable index: vectors in Qdrant, keywords in BM25, results fused by rank."""

import re
import threading
import uuid
from collections import defaultdict
from collections.abc import Iterable
from typing import Literal

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict
from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Plus

from pharma_assist.rag.chunking import SourceFile, chunk_source, searchable_text, slugify

SearchMode = Literal["dense", "keyword", "hybrid"]

# fmt: off
STOP_WORDS = frozenset([
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from", "how",
    "i", "if", "in", "is", "it", "of", "on", "or", "should", "that", "the", "to", "was", "we",
    "what", "when", "which", "who", "will", "with",
])
# fmt: on


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP_WORDS]


def fuse_rankings(rankings: Iterable[list[str]], k: int = 60) -> list[str]:
    """Reciprocal rank fusion.

    Vector and BM25 scores use different scales, so only the positions are combined.
    """
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for position, item in enumerate(ranking, start=1):
            scores[item] += 1 / (k + position)
    return sorted(scores, key=lambda item: (-scores[item], item))


class DocumentIndex:
    def __init__(
        self, client: QdrantClient, embeddings: Embeddings, name: str, chunk_size: int, overlap: int
    ) -> None:
        self._client = client
        self._embeddings = embeddings
        # Vectors from another model or chunk size are not comparable, so they get their own space.
        self._collection = f"{slugify(name)}-{chunk_size}-{overlap}"
        self._chunk_size = chunk_size
        self._overlap = overlap
        self._write_lock = threading.Lock()
        self._chunks: dict[str, Document] = {}
        self._bm25: tuple[list[str], BM25Plus] | None = None
        self._ensure_collection()
        self._reload()

    @property
    def version(self) -> str:
        """Changes whenever the content changes. The answer cache uses it."""
        hashes = sorted(f"{doc_id}:{digest}" for doc_id, digest in self._stored_hashes().items())
        return uuid.uuid5(uuid.NAMESPACE_OID, "|".join(hashes)).hex[:12]

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    @property
    def titles(self) -> list[str]:
        return sorted({chunk.metadata["title"] for chunk in self._chunks.values()})

    def sync(self, sources: list[SourceFile]) -> dict[str, int]:
        """Make the index match the files, embedding only what is new or changed."""
        with self._write_lock:
            stored = self._stored_hashes()
            wanted = {source.doc_id: source.content_hash for source in sources}
            stale = [doc_id for doc_id, digest in stored.items() if wanted.get(doc_id) != digest]
            changed = [s for s in sources if stored.get(s.doc_id) != s.content_hash]
            self._delete(stale)
            self._insert(changed)
            self._reload()
            return {"added": len(changed), "removed": len(stale), "chunks": self.chunk_count}

    def upsert(self, source: SourceFile) -> int:
        """Add or replace one document and return its number of chunks."""
        with self._write_lock:
            self._delete([source.doc_id])
            count = self._insert([source])
            self._reload()
            return count

    def search(self, query: str, k: int, mode: SearchMode = "hybrid") -> list[Document]:
        pool = max(k * 4, 20)
        rankings = []
        if mode in ("dense", "hybrid"):
            rankings.append(self._dense(query, pool))
        if mode in ("keyword", "hybrid"):
            rankings.append(self._keyword(query, pool))
        chunks = self._chunks
        return [chunks[i] for i in fuse_rankings(rankings) if i in chunks][:k]

    def _dense(self, query: str, limit: int) -> list[str]:
        vector = self._embeddings.embed_query(query)
        result = self._client.query_points(self._collection, query=vector, limit=limit)
        return [point.payload["chunk_id"] for point in result.points if point.payload]

    def _keyword(self, query: str, limit: int) -> list[str]:
        if self._bm25 is None:
            return []
        ids, bm25 = self._bm25
        tokens = tokenize(query)
        scores = bm25.get_scores(tokens)
        # BM25Plus scores a chunk slightly above zero even when no word matches: that is the floor.
        floor = sum(bm25.idf.get(token, 0) * bm25.delta for token in tokens)
        ranked = sorted(zip(ids, scores, strict=True), key=lambda pair: (-pair[1], pair[0]))
        return [chunk_id for chunk_id, score in ranked[:limit] if score > floor + 1e-9]

    def _ensure_collection(self) -> None:
        if not self._client.collection_exists(self._collection):
            size = len(self._embeddings.embed_query("size check"))
            self._client.create_collection(
                self._collection,
                vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE),
            )

    def _stored_hashes(self) -> dict[str, str]:
        return {c.metadata["doc_id"]: c.metadata["doc_hash"] for c in self._chunks.values()}

    def _insert(self, sources: list[SourceFile]) -> int:
        chunks = [c for s in sources for c in chunk_source(s, self._chunk_size, self._overlap)]
        if not chunks:
            return 0
        vectors = self._embeddings.embed_documents([searchable_text(chunk) for chunk in chunks])
        self._client.upsert(
            self._collection,
            points=[
                models.PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, chunk.metadata["chunk_id"])),
                    vector=vector,
                    payload={**chunk.metadata, "text": chunk.page_content},
                )
                for chunk, vector in zip(chunks, vectors, strict=True)
            ],
        )
        return len(chunks)

    def _delete(self, doc_ids: list[str]) -> None:
        if doc_ids:
            match = models.FieldCondition(key="doc_id", match=models.MatchAny(any=doc_ids))
            self._client.delete(self._collection, models.Filter(must=[match]))

    def _reload(self) -> None:
        """Rebuild the in-memory copy, then swap it in, so searches never see a half-built one."""
        chunks: dict[str, Document] = {}
        offset = None
        while True:
            points, offset = self._client.scroll(self._collection, limit=500, offset=offset)
            for point in points:
                payload = dict(point.payload or {})
                text = payload.pop("text")
                chunks[payload["chunk_id"]] = Document(page_content=text, metadata=payload)
            if offset is None:
                break
        ids = sorted(chunks)
        corpus = [tokenize(searchable_text(chunks[i])) for i in ids]
        self._chunks = chunks
        self._bm25 = (ids, BM25Plus(corpus)) if corpus else None


class HybridRetriever(BaseRetriever):
    """Lets the index be used anywhere LangChain expects a retriever."""

    index: DocumentIndex
    k: int = 5
    mode: SearchMode = "hybrid"

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        return self.index.search(query, self.k, self.mode)
