import json
import logging
import os
import re
import shutil
import tempfile
import threading
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path

from qdrant_client import QdrantClient, models
from rank_bm25 import BM25L

from src.embeddings import embed_documents, embed_query, embedding_config
from src.chunking import tokenize_vi, tokenize_vi_unaccented, validate_hierarchy
from src.models import Chunk

_keepalive_lock = threading.Lock()
_keepalive_stop: threading.Event | None = None


def make_qdrant_client() -> QdrantClient:
    return QdrantClient(
        url=os.getenv("QDRANT_URL", "http://127.0.0.1:6333"),
        api_key=os.getenv("QDRANT_API_KEY") or None,
    )


def ping_qdrant(client: QdrantClient | None = None) -> bool:
    try:
        (client or make_qdrant_client()).get_collections()
        return True
    except Exception:
        logging.warning("Qdrant keepalive ping failed", exc_info=True)
        return False


def start_qdrant_keepalive(
    interval_hours: float | None = None,
    client_factory=make_qdrant_client,
) -> threading.Event | None:
    """Start a single daemon thread that periodically pings remote Qdrant Cloud."""
    global _keepalive_stop
    url = os.getenv("QDRANT_URL", "http://127.0.0.1:6333").strip()
    if interval_hours is None:
        raw = os.getenv("QDRANT_KEEPALIVE_HOURS", "").strip()
        if raw:
            interval_hours = float(raw)
        elif url.lower().startswith("https://"):
            interval_hours = 6.0
        else:
            return None
    if interval_hours <= 0:
        return None
    interval_seconds = interval_hours * 3600.0
    with _keepalive_lock:
        if _keepalive_stop is not None and not _keepalive_stop.is_set():
            return _keepalive_stop
        stop_event = threading.Event()

        def _loop() -> None:
            while not stop_event.wait(interval_seconds):
                try:
                    ping_qdrant(client_factory())
                except Exception:
                    logging.warning("Qdrant keepalive client creation failed", exc_info=True)

        threading.Thread(target=_loop, name="qdrant-keepalive", daemon=True).start()
        _keepalive_stop = stop_event
        return stop_event


@dataclass
class RetrievalIndex:
    chunks: dict[str, Chunk]
    tokenizer_mode: str
    bm25: BM25L
    qdrant: QdrantClient
    collection: str
    embedding_model: str
    embedding_revision: str | None = None
    hierarchy: dict[str, dict] | None = None
    doc_ids: tuple[str, ...] = ()
    bm25_folded: BM25L | None = None
    _scoped_cache: dict[tuple[str, ...], tuple[BM25L, BM25L]] = field(default_factory=dict, repr=False, compare=False)
    _scoped_lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def scoped(self, doc_ids: tuple[str, ...]) -> "RetrievalIndex":
        if not doc_ids:
            return self
        selected = set(doc_ids)
        if not selected <= {chunk.doc_id for chunk in self.chunks.values()}:
            raise ValueError("Selected documents are not in this index")
        key = tuple(sorted(selected))
        chunks = {chunk_id: chunk for chunk_id, chunk in self.chunks.items() if chunk.doc_id in selected}
        with self._scoped_lock:
            if key in self._scoped_cache:
                pair = self._scoped_cache.pop(key)
                self._scoped_cache[key] = pair
                return replace(self, chunks=chunks, doc_ids=key, bm25=pair[0], bm25_folded=pair[1])
        bm25 = BM25L([tokenize_vi(chunk.text, self.tokenizer_mode) for chunk in chunks.values()])
        bm25_folded = BM25L([tokenize_vi_unaccented(chunk.text, self.tokenizer_mode) for chunk in chunks.values()])
        pair = (bm25, bm25_folded)
        with self._scoped_lock:
            if key in self._scoped_cache:
                pair = self._scoped_cache.pop(key)
                self._scoped_cache[key] = pair
            else:
                if len(self._scoped_cache) >= 8:
                    self._scoped_cache.pop(next(iter(self._scoped_cache)))
                self._scoped_cache[key] = pair
        return replace(self, chunks=chunks, doc_ids=key, bm25=pair[0], bm25_folded=pair[1])

    @classmethod
    def build(
        cls,
        chunks: list[Chunk],
        output_dir: Path | str,
        tokenizer_mode: str,
        embedding_model: str,
        qdrant_client: QdrantClient | None = None,
        hierarchy_nodes: list[dict] | None = None,
        reuse_collection: str | None = None,
    ) -> "RetrievalIndex":
        if hierarchy_nodes is None and any(chunk.parent_id for chunk in chunks):
            raise ValueError("Parented chunks require hierarchy nodes")
        if not chunks:
            raise ValueError("Cannot build an empty retrieval index")
        target = Path(output_dir)
        if target.exists():
            raise FileExistsError(f"Index directory already exists: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        hierarchy = validate_hierarchy(chunks, hierarchy_nodes) if hierarchy_nodes is not None else None
        tokens = [tokenize_vi(chunk.text, tokenizer_mode) for chunk in chunks]
        folded_tokens = [tokenize_vi_unaccented(chunk.text, tokenizer_mode) for chunk in chunks]
        client = qdrant_client or make_qdrant_client()
        collection = "ppl_" + re.sub(r"[^A-Za-z0-9_]", "_", target.name)
        if client.collection_exists(collection):
            raise FileExistsError(f"Qdrant collection already exists: {collection}")
        point_ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, chunk.chunk_id)) for chunk in chunks]
        reused_vectors: dict[str, list[float]] = {}
        if reuse_collection and client.collection_exists(reuse_collection):
            for start in range(0, len(point_ids), 128):
                batch_ids = point_ids[start : start + 128]
                records = client.retrieve(
                    reuse_collection,
                    ids=batch_ids,
                    with_vectors=True,
                    with_payload=False,
                )
                for record in records:
                    if record.vector is not None:
                        reused_vectors[str(record.id)] = (
                            record.vector.tolist() if hasattr(record.vector, "tolist") else list(record.vector)
                        )
        missing_indices = [idx for idx, pid in enumerate(point_ids) if pid not in reused_vectors]
        if missing_indices:
            new_vectors = embed_documents([chunks[idx].text for idx in missing_indices], embedding_model)
            if len(new_vectors) != len(missing_indices):
                raise ValueError("Embedding API returned an unexpected number of vectors")
            for idx, vector in zip(missing_indices, new_vectors):
                reused_vectors[point_ids[idx]] = vector.tolist() if hasattr(vector, "tolist") else list(vector)
        vectors = [reused_vectors[pid] for pid in point_ids]
        staging = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=target.parent))
        created = False
        try:
            client.create_collection(collection, vectors_config=models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE))
            created = True
            client.create_payload_index(
                collection,
                field_name="doc_id",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
            for start in range(0, len(chunks), 32):
                points = []
                for chunk, pid, vector in zip(
                    chunks[start : start + 32],
                    point_ids[start : start + 32],
                    vectors[start : start + 32],
                ):
                    points.append(models.PointStruct(
                        id=pid,
                        vector=vector,
                        payload={"chunk_id": chunk.chunk_id, "doc_id": chunk.doc_id},
                    ))
                client.upsert(
                    collection,
                    points=points,
                    wait=True,
                )
            (staging / "chunks.jsonl").write_text(
                "\n".join(json.dumps(chunk.to_dict(), ensure_ascii=False) for chunk in chunks) + "\n",
                encoding="utf-8",
            )
            if hierarchy_nodes is not None:
                (staging / "hierarchy.jsonl").write_text(
                    "\n".join(json.dumps(node, ensure_ascii=False) for node in hierarchy_nodes) + "\n",
                    encoding="utf-8",
                )
            (staging / "index_meta.json").write_text(
                json.dumps({
                    "tokenizer_mode": tokenizer_mode,
                    "embedding_model": embedding_model,
                    "embedding_revision": None,
                    "embedding_config": embedding_config(embedding_model),
                    "chunk_count": len(chunks),
                    "collection": collection,
                    "hierarchy_node_count": len(hierarchy_nodes) if hierarchy_nodes is not None else None,
                }, ensure_ascii=False), encoding="utf-8",
            )
            if client.count(collection, exact=True).count != len(chunks):
                raise ValueError("Qdrant point count does not match corpus")
            staging.rename(target)
        except Exception:
            if created:
                client.delete_collection(collection)
            shutil.rmtree(staging)
            raise
        return cls(
            {chunk.chunk_id: chunk for chunk in chunks},
            tokenizer_mode,
            BM25L(tokens),
            client,
            collection,
            embedding_model,
            None,
            hierarchy,
            bm25_folded=BM25L(folded_tokens),
        )

    @classmethod
    def load(cls, index_dir: Path | str, qdrant_client: QdrantClient | None = None) -> "RetrievalIndex":
        source = Path(index_dir)
        meta = json.loads((source / "index_meta.json").read_text(encoding="utf-8"))
        chunks = [
            Chunk(**json.loads(line))
            for line in (source / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
            if line
        ]
        if len(chunks) != meta["chunk_count"]:
            raise ValueError("Index metadata does not match chunk count")
        if meta["hierarchy_node_count"] is None and any(chunk.parent_id for chunk in chunks):
            raise ValueError("Parented chunks require hierarchy nodes")
        tokens = [tokenize_vi(chunk.text, meta["tokenizer_mode"]) for chunk in chunks]
        folded_tokens = [tokenize_vi_unaccented(chunk.text, meta["tokenizer_mode"]) for chunk in chunks]
        expected = meta["embedding_config"]
        current = embedding_config(os.getenv("EMBEDDING_MODEL") or meta["embedding_model"])
        if (expected.get("provider"), expected.get("model")) != (current["provider"], current["model"]):
            raise ValueError("Embedding configuration differs from this index; rebuild the corpus")
        client = qdrant_client or make_qdrant_client()
        if not client.collection_exists(meta["collection"]):
            raise FileNotFoundError(f"Qdrant collection not found: {meta['collection']}")
        hierarchy = None
        if meta["hierarchy_node_count"] is not None:
            nodes = [json.loads(line) for line in (source / "hierarchy.jsonl").read_text(encoding="utf-8").splitlines() if line]
            hierarchy = validate_hierarchy(chunks, nodes)
        return cls(
            {chunk.chunk_id: chunk for chunk in chunks},
            meta["tokenizer_mode"],
            BM25L(tokens),
            client,
            meta["collection"],
            meta["embedding_model"],
            meta.get("embedding_revision"),
            hierarchy=hierarchy,
            bm25_folded=BM25L(folded_tokens),
        )

    def expand_chunk_with_coverage(
        self,
        chunk: Chunk,
        max_words: int = 900,
        exclude_node_ids: frozenset[str] | set[str] | None = None,
    ) -> tuple[Chunk, frozenset[str]]:
        if max_words <= 0:
            raise ValueError("max_words must be positive")
        parent = (self.hierarchy or {}).get(chunk.parent_id)
        if parent is None:
            return chunk, frozenset()
        siblings = [self.chunks[child_id] for child_id in parent["children"] if child_id in self.chunks]
        position = next(index for index, sibling in enumerate(siblings) if sibling.chunk_id == chunk.chunk_id)
        start, end = chunk.word_start, chunk.word_end
        selected = [chunk]
        left, right = position - 1, position + 1
        while left >= 0 or right < len(siblings):
            options = []
            if left >= 0:
                candidate = siblings[left]
                options.append((end - min(start, candidate.word_start), "left", candidate))
            if right < len(siblings):
                candidate = siblings[right]
                options.append((max(end, candidate.word_end) - start, "right", candidate))
            fitting = [item for item in options if item[0] <= max_words]
            if not fitting:
                break
            _, side, candidate = min(fitting, key=lambda item: item[0])
            selected.append(candidate)
            start, end = min(start, candidate.word_start), max(end, candidate.word_end)
            if side == "left":
                left -= 1
            else:
                right += 1
        parent_words = parent["text"].split()
        body = " ".join(parent_words[start:end])
        covered: set[str] = set()
        if parent["kind"] == "page" and start == 0 and end >= len(parent_words):
            covered.add(parent["node_id"])
        page_start = min(item.page for item in selected)
        page_end = max(item.page_end or item.page for item in selected)
        section = (self.hierarchy or {}).get(parent["parent_id"])
        if section and section["kind"] in {"section", "document"} and parent["kind"] == "page":
            pages = [self.hierarchy[child_id] for child_id in section["children"] if child_id in self.hierarchy and self.hierarchy[child_id]["kind"] == "page"]
            position = next(index for index, page in enumerate(pages) if page["node_id"] == parent["node_id"])
            parts = [body]
            used = len(body.split())
            for side, adjacent in (("left", position - 1), ("right", position + 1)):
                if not 0 <= adjacent < len(pages):
                    continue
                page = pages[adjacent]
                if exclude_node_ids and page["node_id"] in exclude_node_ids:
                    continue
                if not page["text"] or used + len(page["text"].split()) > max_words:
                    continue
                if side == "left":
                    parts.insert(0, page["text"])
                    page_start = min(page_start, int(page["title"].split()[-1]))
                else:
                    parts.append(page["text"])
                    page_end = max(page_end, int(page["title"].split()[-1]))
                covered.add(page["node_id"])
                used += len(page["text"].split())
            body = " ".join(parts)
        text = f"{chunk.section}\n{body}" if chunk.section else body
        return replace(chunk, text=text, page=page_start, page_end=page_end, word_start=start, word_end=end), frozenset(covered)

    def expand_chunk(self, chunk: Chunk, max_words: int = 900) -> Chunk:
        return self.expand_chunk_with_coverage(chunk, max_words)[0]

    def sparse_scores(self, query: str, limit: int) -> dict[str, float]:
        identifiers = list(self.chunks)
        accented = self.bm25.get_scores(tokenize_vi(query, self.tokenizer_mode))
        if self.bm25_folded is not None:
            folded = self.bm25_folded.get_scores(tokenize_vi_unaccented(query, self.tokenizer_mode))
            values = [0.65 * float(a) + 0.35 * float(f) for a, f in zip(accented, folded)]
        else:
            values = [float(a) for a in accented]
        order = sorted(range(len(values)), key=lambda index: -values[index])[:limit]
        return {identifiers[index]: values[index] for index in order if values[index] > 0}

    def dense_scores(self, query: str, limit: int) -> dict[str, float]:
        vector = embed_query(query, self.embedding_model)
        points = self.qdrant.query_points(
            collection_name=self.collection,
            query=vector.tolist() if hasattr(vector, "tolist") else list(vector),
            limit=limit,
            with_payload=True,
            query_filter=models.Filter(must=[models.FieldCondition(
                key="doc_id", match=models.MatchAny(any=list(self.doc_ids)),
            )]) if self.doc_ids else None,
        ).points
        return {point.payload["chunk_id"]: float(point.score) for point in points}
