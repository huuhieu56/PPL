import json

import pytest
from qdrant_client import QdrantClient

from src.chunking import build_hierarchy
from src.documents import PageText
from src.embeddings import api_embeddings, embedding_config
from src.index import RetrievalIndex
from src.models import Chunk, RagConfig
from src.retrieval import minmax_scores


@pytest.fixture(autouse=True)
def configure_api_embeddings(monkeypatch):
    monkeypatch.setenv("EMBEDDING_API_KEY", "test-key")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "https://embeddings.example/v1")
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    api_embeddings.cache_clear()
    yield
    api_embeddings.cache_clear()


def _mock_openai_embeddings(monkeypatch, doc_fn=None, query_fn=None):
    class APIEmbeddings:
        def __init__(self, **_kwargs):
            pass

        def embed_documents(self, texts):
            if doc_fn is not None:
                return doc_fn(texts)
            return [[1.0, 0.0] for _ in texts]

        def embed_query(self, text):
            if query_fn is not None:
                return query_fn(text)
            return [1.0, 0.0]

    monkeypatch.setattr("langchain_openai.OpenAIEmbeddings", APIEmbeddings)


def test_embedding_config_requires_api_key_and_model(monkeypatch):
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    monkeypatch.setenv("EMBEDDING_MODEL", "text-embedding-3-small")
    with pytest.raises(ValueError, match="EMBEDDING_API_KEY"):
        embedding_config("text-embedding-3-small")

    monkeypatch.setenv("EMBEDDING_API_KEY", "test-key")
    with pytest.raises(ValueError, match="model|EMBEDDING_MODEL"):
        embedding_config("")


def test_embedding_config_strips_trailing_embeddings_suffix(monkeypatch):
    monkeypatch.setenv("EMBEDDING_API_KEY", "test-key")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "http://localhost:20128/v1/embeddings/")
    config = embedding_config("text-embedding-3-small")
    assert config == {
        "provider": "api",
        "model": "text-embedding-3-small",
        "base_url": "http://localhost:20128/v1",
    }


def test_qdrant_index_persists_searchable_chunks_without_numpy_file(tmp_path, monkeypatch):
    _mock_openai_embeddings(
        monkeypatch,
        doc_fn=lambda texts: [[1.0, 0.0] if text in {"toán học", "định nghĩa"} else [0.0, 1.0] for text in texts],
        query_fn=lambda text: [1.0, 0.0] if text in {"toán học", "định nghĩa"} else [0.0, 1.0],
    )
    chunks = [
        Chunk("c1", "d1", "Toán", "textbook", 1, "", "toán học"),
        Chunk("c2", "d2", "Văn", "slide", 2, "", "văn học"),
    ]
    client = QdrantClient(":memory:")
    index_dir = tmp_path / "version1"
    RetrievalIndex.build(chunks, index_dir, "whitespace", "test-model", qdrant_client=client)
    index = RetrievalIndex.load(index_dir, qdrant_client=client)
    assert not (index_dir / "embeddings.npy").exists()
    points, _ = client.scroll(index.collection, limit=1)
    assert set(points[0].payload) == {"chunk_id", "doc_id"}
    assert index.dense_scores("định nghĩa", 2)["c1"] > index.dense_scores("định nghĩa", 2)["c2"]
    assert index.sparse_scores("không tồn tại", 2) == {}
    scoped = index.scoped(("d2",))
    assert set(scoped.dense_scores("định nghĩa", 2)) == {"c2"}
    assert set(scoped.chunks) == {"c2"}
    assert scoped.sparse_scores("văn học", 2)["c2"] > 0
    assert scoped.sparse_scores("không tồn tại", 2) == {}
    assert scoped.scoped(()) is scoped
    with pytest.raises(ValueError, match="not in this index"):
        index.scoped(("missing",))
    meta = json.loads((index_dir / "index_meta.json").read_text())
    assert meta["embedding_config"]["model"] == "test-model"
    assert meta["embedding_config"]["provider"] == "api"
    assert "embedding_revision" in meta


def test_api_embeddings_used_for_build_and_query(tmp_path, monkeypatch):
    calls = []

    class APIEmbeddings:
        def __init__(self, **kwargs):
            calls.append(("init", kwargs))

        def embed_documents(self, texts):
            calls.append(("documents", texts))
            return [[1.0, 0.0] if "toán" in text else [0.0, 1.0] for text in texts]

        def embed_query(self, text):
            calls.append(("query", text))
            return [1.0, 0.0]

    monkeypatch.setenv("EMBEDDING_MODEL", "api-model")
    monkeypatch.setenv("EMBEDDING_API_KEY", "example-secret")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "https://embeddings.example/v1")
    monkeypatch.setattr("langchain_openai.OpenAIEmbeddings", APIEmbeddings)
    chunks = [Chunk("c1", "d1", "Toán", "slide", 1, "", "toán học")]
    client = QdrantClient(":memory:")
    path = tmp_path / "remote"
    RetrievalIndex.build(chunks, path, "whitespace", "api-model", qdrant_client=client)
    index = RetrievalIndex.load(path, qdrant_client=client)
    assert index.dense_scores("định nghĩa", 1)["c1"] > 0
    assert ("documents", ["toán học"]) in calls
    assert ("query", "định nghĩa") in calls
    assert any(item[0] == "init" and item[1]["api_key"] == "example-secret" for item in calls)
    # Changing proxy/base_url for the same embedding model must still load cleanly
    monkeypatch.setenv("EMBEDDING_BASE_URL", "http://100.115.84.21:20128/v1")
    reloaded = RetrievalIndex.load(path, qdrant_client=client)
    assert reloaded.embedding_model == "api-model"
    monkeypatch.setenv("EMBEDDING_MODEL", "different-model")
    with pytest.raises(ValueError, match="Embedding configuration"):
        RetrievalIndex.load(path, qdrant_client=client)


def test_all_zero_scores_do_not_become_positive():
    assert minmax_scores({"a": 0.0, "b": 0.0}) == {"a": 0.0, "b": 0.0}


def test_hierarchy_survives_index_reload_and_expands_neighboring_leaf(tmp_path, monkeypatch):
    _mock_openai_embeddings(monkeypatch)
    chunks, nodes = build_hierarchy(
        [PageText(1, "Bài 1", "một hai ba bốn năm sáu bảy tám"), PageText(2, "Bài 1", "chín mười mười_một mười_hai mười_ba mười_bốn mười_lăm mười_sáu")],
        doc_id="d", course="M", source_type="slide", chunk_tokens=8, overlap_tokens=2,
    )
    client = QdrantClient(":memory:")
    index_dir = tmp_path / "hierarchical"
    RetrievalIndex.build(chunks, index_dir, "whitespace", "test", qdrant_client=client, hierarchy_nodes=nodes)
    loaded = RetrievalIndex.load(index_dir, qdrant_client=client)
    expanded = loaded.expand_chunk(chunks[0], max_words=24)

    assert len(loaded.hierarchy) == len(nodes)
    assert (index_dir / "hierarchy.jsonl").is_file()
    assert expanded.parent_id == chunks[0].parent_id
    assert expanded.page == 1 and expanded.page_end == 2
    assert "chín" in expanded.text
    assert expanded.text.count("một hai ba") == 1


def test_index_rejects_hierarchy_with_unlinked_leaf(tmp_path, monkeypatch):
    _mock_openai_embeddings(monkeypatch)
    chunks, nodes = build_hierarchy([PageText(1, "", "Một đoạn nội dung")], doc_id="d", course="M", source_type="textbook", chunk_tokens=20, overlap_tokens=2)
    client = QdrantClient(":memory:")
    index_dir = tmp_path / "broken-tree"
    RetrievalIndex.build(chunks, index_dir, "whitespace", "test", qdrant_client=client, hierarchy_nodes=nodes)
    nodes[-1]["children"].remove(chunks[0].chunk_id)
    (index_dir / "hierarchy.jsonl").write_text("\n".join(json.dumps(node) for node in nodes) + "\n")

    with pytest.raises(ValueError, match="child|parent"):
        RetrievalIndex.load(index_dir, qdrant_client=client)


def test_default_parent_budget_expands_real_size_leaf(tmp_path, monkeypatch):
    _mock_openai_embeddings(monkeypatch)
    chunks, nodes = build_hierarchy([PageText(1, "Bài 1", " ".join(f"t{i}" for i in range(900)))], doc_id="d", course="M", source_type="slide", chunk_tokens=450, overlap_tokens=75)
    index = RetrievalIndex.build(chunks, tmp_path / "real-size", "whitespace", "test", qdrant_client=QdrantClient(":memory:"), hierarchy_nodes=nodes)
    expanded = index.expand_chunk(chunks[0], RagConfig().context_parent_words)
    assert expanded.word_end > chunks[0].word_end
    assert "t500" in expanded.text


def test_index_refuses_parented_chunks_without_hierarchy(tmp_path, monkeypatch):
    _mock_openai_embeddings(monkeypatch)
    chunk = Chunk("c1", "d1", "M", "slide", 1, "", "nội dung", 1, "parent", 0, 1)
    with pytest.raises(ValueError, match="hierarchy"):
        RetrievalIndex.build([chunk], tmp_path / "missing-tree", "whitespace", "test", qdrant_client=QdrantClient(":memory:"))


def test_failed_upsert_removes_partial_index_and_collection(tmp_path, monkeypatch):
    _mock_openai_embeddings(monkeypatch)
    client = QdrantClient(":memory:")

    def fail_upsert(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(client, "upsert", fail_upsert)
    target = tmp_path / "partial"
    with pytest.raises(RuntimeError, match="disk full"):
        RetrievalIndex.build([Chunk("c1", "d1", "M", "slide", 1, "", "nội dung")], target, "whitespace", "test", qdrant_client=client)
    assert not target.exists()
    assert not client.collection_exists("ppl_partial")


def test_build_reuses_vectors_from_previous_collection_and_creates_payload_index(tmp_path, monkeypatch):
    from qdrant_client import models

    embedded_batches = []
    monkeypatch.setattr(
        "src.index.embed_documents",
        lambda texts, _model: embedded_batches.append(list(texts)) or [[1.0, 0.0] for _ in texts],
    )
    c1 = Chunk("c1", "d1", "Toán", "slide", 1, "", "toán học")
    c2 = Chunk("c2", "d2", "Văn", "slide", 1, "", "văn học")
    client = QdrantClient(":memory:")
    payload_index_calls = []
    original_create_payload_index = client.create_payload_index

    def spy_create_payload_index(collection_name, field_name, field_schema=None, **kwargs):
        payload_index_calls.append((collection_name, field_name, field_schema))
        return original_create_payload_index(collection_name, field_name, field_schema=field_schema, **kwargs)

    monkeypatch.setattr(client, "create_payload_index", spy_create_payload_index)
    v1 = RetrievalIndex.build([c1], tmp_path / "v1", "whitespace", "api-model", qdrant_client=client)
    v2 = RetrievalIndex.build(
        [c1, c2], tmp_path / "v2", "whitespace", "api-model",
        qdrant_client=client, reuse_collection=v1.collection,
    )
    assert embedded_batches == [["toán học"], ["văn học"]]
    assert client.count(v2.collection, exact=True).count == 2
    assert (v1.collection, "doc_id", models.PayloadSchemaType.KEYWORD) in payload_index_calls
    assert (v2.collection, "doc_id", models.PayloadSchemaType.KEYWORD) in payload_index_calls


def test_scoped_caches_bm25_instance_for_same_doc_ids(tmp_path, monkeypatch):
    monkeypatch.setattr("src.index.embed_documents", lambda texts, _model: [[1.0, 0.0] for _ in texts])
    chunks = [Chunk("c1", "d1", "M", "slide", 1, "", "alpha"), Chunk("c2", "d2", "M", "slide", 1, "", "beta")]
    index = RetrievalIndex.build(chunks, tmp_path / "v1", "whitespace", "api-model", qdrant_client=QdrantClient(":memory:"))
    first = index.scoped(("d1",))
    second = index.scoped(("d1",))
    assert first.bm25 is second.bm25


def test_dual_bm25_matches_unaccented_vietnamese_queries(tmp_path, monkeypatch):
    monkeypatch.setattr("src.index.embed_documents", lambda texts, _model: [[1.0, 0.0] for _ in texts])
    chunks = [
        Chunk("c1", "d1", "Triết học", "textbook", 1, "", "Triết học Mác - Lênin và quy luật phủ định biện chứng."),
        Chunk("c2", "d2", "Pháp luật", "textbook", 1, "", "Quyền và nghĩa vụ của viên chức nhà nước."),
    ]
    index = RetrievalIndex.build(chunks, tmp_path / "dual-bm25", "whitespace", "api-model", qdrant_client=QdrantClient(":memory:"))
    unaccented_scores = index.sparse_scores("triet hoc mac lenin phu dinh bien chung", 2)
    accented_scores = index.sparse_scores("triết học mác lênin phủ định biện chứng", 2)
    assert "c1" in unaccented_scores and unaccented_scores["c1"] > unaccented_scores.get("c2", 0.0)
    assert accented_scores["c1"] > unaccented_scores["c1"]
    scoped = index.scoped(("d2",))
    assert "c2" in scoped.sparse_scores("nghia vu vien chuc nha nuoc", 2)


def test_qdrant_keepalive_skips_local_http_and_pings_when_enabled(monkeypatch):
    import time
    from src.index import start_qdrant_keepalive

    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:6333")
    monkeypatch.delenv("QDRANT_KEEPALIVE_HOURS", raising=False)
    assert start_qdrant_keepalive() is None

    pings = []

    class FakeClient:
        def get_collections(self):
            pings.append(1)
            return []

    stop = start_qdrant_keepalive(interval_hours=0.00001, client_factory=FakeClient)
    assert stop is not None
    try:
        deadline = time.monotonic() + 2.0
        while not pings and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(pings) >= 1
    finally:
        stop.set()
