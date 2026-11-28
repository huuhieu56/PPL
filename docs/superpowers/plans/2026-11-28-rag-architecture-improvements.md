# RAG Architecture Improvements & 2-Tier Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Refactor the RAG system to a pure-API, resource-efficient, Vietnamese-aware architecture with fixed retrieval/expansion/citation/refusal behavior, and build + run a 2-tier academic evaluation suite (deterministic IR/ablation/refusal + Ragas generation).

**Architecture:** Preserve the clean modular pipeline and atomic versioned-corpus publish flow (`src/corpus.py`, `src/index.py`, `src/storage.py`), eliminating local transformer debt, adding Qdrant vector reuse across corpus versions + post-publish garbage collection + `doc_id` payload indexing + LRU-cached scoped BM25 + SQLite WAL. Upgrade Vietnamese processing (NFC + punctuation-aware tokenization + clean indexed text without `[Trang N]` prefixes), fix adjacent-page expansion deduplication, grouped citation parsing, follow-up intent preservation, and add a 2-tier evaluation pipeline (`eval/eval_retrieval.py` + `eval/run_eval.py`).

**Tech Stack:** Python 3.11+, Streamlit, PyMuPDF, python-docx, python-pptx, rank-bm25, qdrant-client, langchain-openai, PyYAML, SQLite, Ragas, pytest.

**Spec:** [2026-11-28-rag-architecture-improvements-design.md](file:///home/peterjohn/Documents/PPL/docs/superpowers/specs/2026-11-28-rag-architecture-improvements-design.md)

## Global Constraints

- Python 3.11+ with existing core dependencies only — NO external Vietnamese NLP libraries (`pyvi`, `underthesea`) and NO `sentence-transformers`.
- All unit/regression tests in `tests/` MUST run 100% offline (mock HTTP/API calls, `QdrantClient(":memory:")`).
- Preserve atomic corpus publish & rollback semantics: failed indexing must never corrupt the active corpus or SQLite pointers.
- Preserve SQLite table schemas in `data/app.db` (no destructive migrations).
- Use `.venv/bin/python -m pytest` to run tests.

## Review Focus

1. **NFD vs NFC & punctuation mismatch in Vietnamese**: Queries in NFC with punctuation (e.g. `"tế bào?"`, `"(AI101)"`) against NFD-extracted PDF text must match in BM25 and `adaptive_alpha` IDF lookup. (Tested in Task 2)
2. **Vector reuse safety on embedding config change**: Switching `EMBEDDING_MODEL` or `EMBEDDING_BASE_URL` must NEVER reuse vectors from an incompatible previous Qdrant collection. (Tested in Task 3)
3. **Atomic rollback on mid-build failure**: If embedding API or Qdrant upsert fails during `index_corpus`, the previous active collection, disk directories, and SQLite state remain intact and no partial collection is left behind. (Tested in Task 3)
4. **Grouped citations with mixed valid/invalid indices**: `"[1, 99]"` keeps `[1]`, `"[1; 2]"` cites both 1 and 2, and `"[99, 100]"` triggers refusal. (Tested in Task 4)
5. **Cross-page provenance matching in `generate_dataset.py`**: A Ragas `reference_context` spanning two adjacent pages must resolve to both page numbers rather than returning an empty `expected_pages` list. (Tested in Task 5)

---

### Task 1: Pure-API Config, Embeddings & Reranking with Retry

**Files:**
- Modify: `src/embeddings.py`
- Modify: `src/reranking.py`
- Modify: `configs/default.yaml`
- Modify: `.env.example`
- Modify: `tests/test_core.py`
- Modify: `tests/test_qdrant_index.py`

**Interfaces:**
- Consumes: `src.models.SearchResult`
- Produces:
  - `src.embeddings.embedding_config(model: str) -> dict[str, str]` returning `{"provider": "api", "model": model, "base_url": base_url}`
  - `src.embeddings.embed_documents(texts: list[str], model: str) -> list[list[float]]`
  - `src.embeddings.embed_query(text: str, model: str) -> list[float]`
  - `src.reranking.rerank_config() -> dict[str, str]` returning `{"api_key": ..., "base_url": ..., "model": ...}`
  - `src.reranking.rerank(query: str, results: list[SearchResult], limit: int = 20) -> tuple[list[SearchResult], float]`
  - `configs/default.yaml` with `chunking: {chunk_words: 450, overlap_words: 75}`

- [ ] **Step 1: Write failing tests for pure-API embeddings, `rerank_config`, and rerank retry**

In `tests/test_core.py`, update `test_reranker_api_orders_candidates_and_rejects_invalid_indices` and add `test_rerank_uses_dedicated_env_and_retries_transient_error`:
```python
def test_rerank_uses_dedicated_env_and_retries_transient_error(monkeypatch):
    import io
    from urllib.error import URLError

    monkeypatch.setenv("RERANK_API_KEY", "rerank-secret")
    monkeypatch.setenv("RERANK_BASE_URL", "https://rerank.example/v1/rerank")
    monkeypatch.setenv("RERANK_MODEL", "custom/rerank-model")
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    monkeypatch.setattr("src.reranking.time.sleep", lambda _s: None)
    candidates = [SearchResult(Chunk("a", "d", "M", "slide", 1, "", "alpha"), 1.0, 1, "rrf")]
    attempts = []

    def respond(request, timeout):
        attempts.append((request.full_url, request.get_header("Authorization"), json.loads(request.data)["model"]))
        if len(attempts) == 1:
            raise URLError("temporary network glitch")
        return io.BytesIO(json.dumps({"results": [{"index": 0, "relevance_score": 0.85}]}).encode())

    monkeypatch.setattr("src.reranking.urlopen", respond)
    ranked, _ = rerank("alpha", candidates)
    assert len(attempts) == 2
    assert attempts[0] == ("https://rerank.example/v1/rerank", "Bearer rerank-secret", "custom/rerank-model")
    assert ranked[0].score == 0.85
```
In `tests/test_qdrant_index.py`, update fixture and tests to use API embeddings (removing local `SentenceTransformer` / CUDA / `load_encoder` tests) and add `test_embedding_config_requires_api_key_and_model`:
```python
def test_embedding_config_requires_api_key_and_model(monkeypatch):
    from src.embeddings import embedding_config

    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    monkeypatch.setenv("EMBEDDING_MODEL", "text-embedding-3-small")
    with pytest.raises(ValueError, match="EMBEDDING_API_KEY"):
        embedding_config("text-embedding-3-small")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_core.py::test_rerank_uses_dedicated_env_and_retries_transient_error tests/test_qdrant_index.py::test_embedding_config_requires_api_key_and_model -v`
Expected: FAIL

- [ ] **Step 3: Refactor `src/embeddings.py`, `src/reranking.py`, `configs/default.yaml`, `.env.example`, and update `src/index.py` call sites for `embed_documents`/`embed_query`**

- In `src/embeddings.py`: remove `DEFAULT_BGE_M3_REVISION`, `load_encoder`, and `EMBEDDING_PROVIDER` branching. `embedding_config(model: str) -> dict[str, str]` validates `model` and `EMBEDDING_API_KEY`, reads `EMBEDDING_BASE_URL` (default `"https://api.openai.com/v1"`), returns `{"provider": "api", "model": model, "base_url": base_url}`. `embed_documents(texts: list[str], model: str)` and `embed_query(text: str, model: str)` call `api_embeddings(...)`. (Accept optional `revision: str | None = None` ignored only if any external caller still passes it? No — update `src/index.py` in this same task so signatures are clean and consistent.)
- In `src/index.py`: update `embed_documents([chunk.text for chunk in chunks], embedding_model)` and `embed_query(query, self.embedding_model)`; remove `DEFAULT_BGE_M3_REVISION` import; keep `embedding_revision: str | None = None` optional in `RetrievalIndex` and `index_meta.json` (`meta.get("embedding_revision")`) for backwards compatibility with existing metadata files.
- In `src/reranking.py`: implement `rerank_config()` reading `RERANK_API_KEY` (fallback `EMBEDDING_API_KEY`), `RERANK_BASE_URL` (default `"https://openrouter.ai/api/v1/rerank"`), `RERANK_MODEL` (default `"voyageai/rerank-2.5-lite"`). Wrap `urlopen` in retry loop (max 2 retries on `URLError`, `TimeoutError`, or `HTTPError` with `code in {429, 500, 502, 503, 504}`, backoff `0.5 * (2 ** attempt)`).
- In `configs/default.yaml`: add `chunking: {chunk_words: 450, overlap_words: 75}`.
- In `.env.example`: remove `EMBEDDING_PROVIDER=api` comment about local SentenceTransformer and add `RERANK_API_KEY`, `RERANK_BASE_URL`, `RERANK_MODEL`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_core.py tests/test_qdrant_index.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/embeddings.py src/reranking.py src/index.py configs/default.yaml .env.example tests/test_core.py tests/test_qdrant_index.py
git commit -m "refactor: move embeddings and reranking to pure-API config with retry"
```

---

### Task 2: Vietnamese NFC Normalization, Punctuation-Aware Tokenization & Clean Indexing (`hierarchical-v11`)

**Files:**
- Modify: `src/documents.py`
- Modify: `src/chunking.py`
- Modify: `src/retrieval.py`
- Modify: `src/corpus.py`
- Modify: `pages/2_Documents.py`
- Modify: `tests/test_core.py`
- Modify: `tests/test_regressions.py`

**Interfaces:**
- Consumes: `configs/default.yaml` (`chunking.chunk_words`, `chunking.overlap_words`)
- Produces:
  - `src.chunking.normalize_vi(text: str) -> str` (Unicode NFC normalization)
  - `src.chunking.tokenize_vi(text: str, mode: str = "whitespace") -> list[str]` (NFC + lowercase + Unicode punctuation-stripping token regex `r"[^\W_]+(?:[-/][^\W_]+)*"`)
  - `src.chunking.build_hierarchy(...)` producing clean chunk/node text WITHOUT `[Trang N]` / `[Đoạn N]` prefixes
  - `src.corpus.build_corpus(...)` writing `"chunking": "hierarchical-v11"` and supporting `chunk_words`/`overlap_words` (with fallback to `chunk_tokens`/`overlap_tokens`)

- [ ] **Step 1: Write failing tests for NFC normalization, punctuation tokenization, IDF key alignment, and clean chunk text**

In `tests/test_core.py`, add:
```python
def test_tokenize_vi_normalizes_nfc_and_strips_punctuation_preserving_codes():
    import unicodedata
    from src.chunking import tokenize_vi

    nfd = unicodedata.normalize("NFD", "Tế bào (CS-101) học kỳ 2024/2025 là gì?")
    nfc_tokens = tokenize_vi(nfd)
    assert nfc_tokens == ["tế", "bào", "cs-101", "học", "kỳ", "2024/2025", "là", "gì"]
    assert all(token == unicodedata.normalize("NFC", token) for token in nfc_tokens)


def test_adaptive_alpha_matches_bm25_idf_for_punctuated_vietnamese_query():
    from rank_bm25 import BM25L
    from src.chunking import tokenize_vi

    bm25 = BM25L([tokenize_vi("Mã môn AI101 là nhập môn trí tuệ nhân tạo."), tokenize_vi("Cơ sở dữ liệu.")])
    idf = {token: float(val) for token, val in bm25.idf.items()}
    alpha, signals = adaptive_alpha("Mã môn AI101?", alpha0=0.5, beta=0.3, idf=idf)
    assert signals["max_idf"] > 0.0
    assert alpha > 0.5
```
Update `test_docx_headings_and_tables_keep_reading_order` in `tests/test_core.py`: assert `"[Đoạn 1]" not in chunks[0].text` and `"[Trang" not in chunks[0].text` and `"Định nghĩa ban đầu" in chunks[0].text`.
Update `test_chunking_preserves_paragraph_boundaries_until_a_paragraph_is_too_long` word offsets to match clean text without `[Đoạn N]` prefix (4 words per block → 8 words for blocks 1–2, 4 words for block 3).

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_core.py::test_tokenize_vi_normalizes_nfc_and_strips_punctuation_preserving_codes tests/test_core.py::test_adaptive_alpha_matches_bm25_idf_for_punctuated_vietnamese_query -v`
Expected: FAIL

- [ ] **Step 3: Implement NFC normalization, punctuation-aware `tokenize_vi`, clean `build_hierarchy`, and `configs/default.yaml` chunking loading**

- In `src/chunking.py`:
  - Add `normalize_vi(text: str) -> str` returning `unicodedata.normalize("NFC", text)`.
  - Update `tokenize_vi(text: str, mode: str = "whitespace") -> list[str]`: normalize NFC, lowercase, if `mode == "whitespace"` return `re.findall(r"[^\W_]+(?:[-/][^\W_]+)*", normalized, flags=re.UNICODE)`. Raise `ValueError` for unsupported modes.
  - In `build_hierarchy(...)`: normalize `page.section` and `page.text` with `normalize_vi`; append `(word, page.page)` from `page.text.split()` WITHOUT injecting `[Trang N]` / `[Đoạn N]` into `words_by_node`.
- In `src/documents.py`: apply `unicodedata.normalize("NFC", ...)` to `section` and `text` when constructing `PageText` in `_extract_pdf`, `_extract_docx`, and `_extract_pptx`.
- In `src/retrieval.py`: update `adaptive_alpha` to use `tokenize_vi(compact)` instead of `re.findall(r"\w+", ...)` when looking up `idf`.
- In `src/corpus.py`: bump chunking version to `"hierarchical-v11"` (only reuse cache when `previous_chunking == "hierarchical-v11"`), resolve `chunk_size = int(config.get("chunk_words", config.get("chunk_tokens")))` and `overlap_size = int(config.get("overlap_words", config.get("overlap_tokens")))`.
- In `pages/2_Documents.py`: load `cfg = load_yaml("configs/default.yaml")`, `retrieval = cfg["retrieval"]`, `chunking = cfg["chunking"]`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_core.py tests/test_regressions.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/documents.py src/chunking.py src/retrieval.py src/corpus.py pages/2_Documents.py tests/test_core.py tests/test_regressions.py
git commit -m "feat: add NFC Vietnamese normalization, punctuation-aware BM25 tokenization, and clean hierarchical-v11 chunks"
```

---

### Task 3: Vector Reuse, Qdrant Payload Index, Automatic Old-Version Cleanup, Scoped BM25 Cache & SQLite WAL

**Files:**
- Modify: `src/index.py`
- Modify: `src/corpus.py`
- Modify: `src/storage.py`
- Modify: `tests/test_qdrant_index.py`
- Modify: `tests/test_regressions.py`

**Interfaces:**
- Consumes: `src.embeddings.embedding_config`, `src.embeddings.embed_documents`
- Produces:
  - `RetrievalIndex.build(..., reuse_collection: str | None = None) -> RetrievalIndex`
  - `RetrievalIndex.scoped(doc_ids: tuple[str, ...]) -> RetrievalIndex` (LRU-cached BM25 per `doc_ids`)
  - `Database.prune_corpus_versions(keep_version: str) -> None`
  - `Database._connect()` with `timeout=10.0`, `PRAGMA journal_mode=WAL`, `PRAGMA busy_timeout=5000`

- [ ] **Step 1: Write failing tests for vector reuse, incompatible-model non-reuse, atomic rollback, scoped BM25 cache, old-version cleanup on add, and SQLite WAL**

In `tests/test_qdrant_index.py`, add:
```python
def test_build_reuses_vectors_from_previous_collection_and_creates_payload_index(tmp_path, monkeypatch):
    embedded_batches = []
    monkeypatch.setattr(
        "src.index.embed_documents",
        lambda texts, _model: embedded_batches.append(list(texts)) or [[1.0, 0.0] for _ in texts],
    )
    c1 = Chunk("c1", "d1", "Toán", "slide", 1, "", "toán học")
    c2 = Chunk("c2", "d2", "Văn", "slide", 1, "", "văn học")
    client = QdrantClient(":memory:")
    v1 = RetrievalIndex.build([c1], tmp_path / "v1", "whitespace", "api-model", qdrant_client=client)
    v2 = RetrievalIndex.build(
        [c1, c2], tmp_path / "v2", "whitespace", "api-model",
        qdrant_client=client, reuse_collection=v1.collection,
    )
    assert embedded_batches == [["toán học"], ["văn học"]]
    assert client.count(v2.collection, exact=True).count == 2


def test_scoped_caches_bm25_instance_for_same_doc_ids(tmp_path, monkeypatch):
    monkeypatch.setattr("src.index.embed_documents", lambda texts, _model: [[1.0, 0.0] for _ in texts])
    chunks = [Chunk("c1", "d1", "M", "slide", 1, "", "alpha"), Chunk("c2", "d2", "M", "slide", 1, "", "beta")]
    index = RetrievalIndex.build(chunks, tmp_path / "v1", "whitespace", "api-model", qdrant_client=QdrantClient(":memory:"))
    first = index.scoped(("d1",))
    second = index.scoped(("d1",))
    assert first.bm25 is second.bm25
```
In `tests/test_regressions.py`, add:
- `test_index_corpus_reuses_vectors_and_cleans_old_version_and_does_not_reuse_on_model_change`: verifies adding doc2 only embeds doc2's chunks, deletes old `ppl_<v1>` collection and `processed/<v1>`/`indexes/<v1>`, and changing `EMBEDDING_MODEL` re-embeds all chunks instead of reusing incompatible vectors.
- `test_sqlite_enables_wal_mode`: verifies `PRAGMA journal_mode` returns `"wal"` on file-backed `Database`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_qdrant_index.py::test_build_reuses_vectors_from_previous_collection_and_creates_payload_index tests/test_qdrant_index.py::test_scoped_caches_bm25_instance_for_same_doc_ids tests/test_regressions.py::test_index_corpus_reuses_vectors_and_cleans_old_version_and_does_not_reuse_on_model_change tests/test_regressions.py::test_sqlite_enables_wal_mode -v`
Expected: FAIL

- [ ] **Step 3: Implement vector reuse, payload index, scoped cache, post-publish cleanup, and SQLite WAL**

- In `src/index.py`:
  - Add `_scoped_cache: dict[tuple[str, ...], BM25L] = field(default_factory=dict, repr=False, compare=False)` on `RetrievalIndex`. In `scoped(doc_ids)`: check `key = tuple(sorted(selected))`; if in cache, reuse `BM25L`; otherwise build `BM25L`, evict oldest if `len >= 8`, store in cache.
  - In `RetrievalIndex.build(..., reuse_collection: str | None = None)`:
    - If `reuse_collection` and `client.collection_exists(reuse_collection)`: retrieve existing points in batches of 128 via `client.retrieve(reuse_collection, ids=batch_ids, with_vectors=True, with_payload=False)` and map `point_id -> vector`.
    - Identify missing chunks, call `embed_documents` ONLY for missing chunks (skip if none missing!), verify count, combine reused + newly embedded vectors.
    - Immediately after `client.create_collection(...)`, call `client.create_payload_index(collection, field_name="doc_id", field_schema=models.PayloadSchemaType.KEYWORD)`.
- In `src/corpus.py`:
  - In `index_corpus`: check if `active` exists and its `index_meta.json` has `meta["embedding_config"] == identity["embedding"]`; if so, pass `reuse_collection=meta["collection"]` to `RetrievalIndex.build(...)`.
  - After `database.publish_corpus(...)` succeeds: prune all `version != corpus.version_id` from Qdrant (`ppl_<version>`), `data/indexes/<version>`, `data/processed/<version>`, and `database.prune_corpus_versions(corpus.version_id)`.
- In `src/storage.py`:
  - In `Database._connect()`: `sqlite3.connect(self.path, timeout=10.0)`; if `str(self.path) != ":memory:"`, run `PRAGMA journal_mode=WAL;` and `PRAGMA busy_timeout=5000;`.
  - Add `prune_corpus_versions(self, keep_version: str) -> None` deleting `corpus_versions WHERE version_id != ?`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_qdrant_index.py tests/test_regressions.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/index.py src/corpus.py src/storage.py tests/test_qdrant_index.py tests/test_regressions.py
git commit -m "perf: reuse Qdrant vectors on rebuild, add payload index, prune old versions, cache scoped BM25, enable SQLite WAL"
```

---

### Task 4: Expansion Deduplication, Grouped Citations, Follow-up Intent Preservation & Refusal UI

**Files:**
- Modify: `src/index.py`
- Modify: `src/rag.py`
- Modify: `pages/3_RAG_Settings.py`
- Modify: `tests/test_core.py`
- Modify: `tests/test_regressions.py`
- Modify: `tests/test_ui.py`

**Interfaces:**
- Consumes: `RetrievalIndex`, `RagConfig`
- Produces:
  - `RetrievalIndex.expand_chunk_with_coverage(chunk: Chunk, max_words: int = 900) -> tuple[Chunk, frozenset[str]]`
  - `RetrievalIndex.expand_chunk(chunk: Chunk, max_words: int = 900) -> Chunk` (delegates to `expand_chunk_with_coverage(...)[0]`)
  - `src.rag._valid_citations(text: str, results) -> tuple[str, list[dict]]` supporting `[1]`, `[1, 2]`, `[1; 2]`, `[1, 99]`
  - `src.rag._prompt(query: str, results, search_query: str | None = None) -> list[dict]`

- [ ] **Step 1: Write failing tests for adjacent-page deduplication, grouped citations, and follow-up intent + token accounting**

In `tests/test_core.py`, add:
```python
def test_rag_deduplicates_adjacent_pages_already_covered_by_expansion(monkeypatch):
    chunks, nodes = build_hierarchy(
        [PageText(1, "Chương 1", "Nội dung trang một."), PageText(2, "Chương 1", "Nội dung trang hai."), PageText(3, "Chương 2", "Nội dung chương hai.")],
        doc_id="d1", course="M", source_type="slide", chunk_tokens=50, overlap_tokens=0,
    )
    monkeypatch.setattr("src.index.embed_documents", lambda texts, _m: [[1.0, 0.0] for _ in texts])
    monkeypatch.setenv("EMBEDDING_API_KEY", "test-key")
    from qdrant_client import QdrantClient
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        index = RetrievalIndex.build(chunks, Path(tmp) / "idx", "whitespace", "api-model", qdrant_client=QdrantClient(":memory:"), hierarchy_nodes=nodes)
        monkeypatch.setattr("src.rag.retrieve", lambda *_args: [SearchResult(c, 1.0 - i * 0.1, i + 1, "dense") for i, c in enumerate(chunks)])
        captured = []
        client = SimpleNamespace(invoke=lambda msgs, **_kw: captured.append(msgs[1]["content"]) or SimpleNamespace(text="Trả lời [1] [2].", usage_metadata={"input_tokens": 5, "output_tokens": 3}))
        answer = answer_question("Hỏi", index, RagConfig(context_k=2, context_parent_words=200, use_reranker=False), client, "test")
        assert [c["chunk_id"] for c in answer.citations] == [chunks[0].chunk_id, chunks[2].chunk_id]
        assert captured[0].count("Nội dung trang hai.") == 1


def test_grouped_citations_keep_valid_numbers_and_strip_invalid():
    from src.rag import _valid_citations

    r1 = SearchResult(Chunk("c1", "d1", "M", "slide", 1, "", "A"), 0.9, 1, "rrf")
    r2 = SearchResult(Chunk("c2", "d1", "M", "slide", 2, "", "B"), 0.8, 2, "rrf")
    cleaned, cited = _valid_citations("Ý một [1, 2], ý hai [1; 99], ý ba [99, 100].", [r1, r2])
    assert "[1, 2]" in cleaned and "[1]" in cleaned and "99" not in cleaned and "100" not in cleaned
    assert [c["number"] for c in cited] == [1, 2]
```
In `tests/test_regressions.py`, add `test_followup_preserves_original_query_and_counts_rewrite_tokens`: verifies prompt contains both original `query` (e.g. `"Tóm tắt ý đó thành bảng"`) and rewritten `search_query`, and `answer.prompt_tokens` / `answer.completion_tokens` include rewrite usage.

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_core.py::test_rag_deduplicates_adjacent_pages_already_covered_by_expansion tests/test_core.py::test_grouped_citations_keep_valid_numbers_and_strip_invalid tests/test_regressions.py::test_followup_preserves_original_query_and_counts_rewrite_tokens -v`
Expected: FAIL

- [ ] **Step 3: Implement `expand_chunk_with_coverage`, grouped `_valid_citations`, follow-up prompt + token accounting, UI scale caption, and UI test timeout fix**

- In `src/index.py`: implement `expand_chunk_with_coverage(self, chunk: Chunk, max_words: int = 900) -> tuple[Chunk, frozenset[str]]` collecting `covered = {chunk.parent_id}` (if non-empty) plus each merged adjacent `page["node_id"]`. Implement `expand_chunk` as `return self.expand_chunk_with_coverage(chunk, max_words)[0]`.
- In `src/rag.py`:
  - In `_valid_citations`: match `r"\[(\d+(?:\s*[,;]\s*\d+)*)\]"` and filter each parsed integer against `valid_numbers`; if none valid return `""`, else record unseen numbers in `cited` and return `"[" + ", ".join(str(n) for n in valid) + "]"`.
  - In `answer_question`: track `rewrite_in, rewrite_out` from `rewrite.usage_metadata` (if present) and add to `RagAnswer.prompt_tokens`/`completion_tokens`.
  - Use `index.expand_chunk_with_coverage(...)` if `hasattr(index, "expand_chunk_with_coverage")` else `(index.expand_chunk(...), frozenset())`. Track `selected_covered: list[frozenset[str]]`; skip candidate if existing word-overlap check matches OR if `covered` intersects any `prev_covered` (when non-empty).
  - Update `_prompt(query: str, results, search_query: str | None = None)`: when `search_query` is provided and `search_query.strip() != query.strip()`, format user message with both original question and clarified search query.
- In `pages/3_RAG_Settings.py`: add concise caption under `threshold` explaining score ranges (`Reranker: 0–1 · Dense: -1–1 · RRF: 0–0.033 · Weighted/Adaptive: 0–1`).
- In `tests/test_ui.py`: pass `timeout=30` to `.run(timeout=30)` on lines 96, 114, 132–135 so cold-start imports do not hit Streamlit's 3s default timeout.

- [ ] **Step 4: Run entire offline test suite**

Run: `.venv/bin/python -m pytest -v`
Expected: 100% PASS

- [ ] **Step 5: Commit**

```bash
git add src/index.py src/rag.py pages/3_RAG_Settings.py tests/test_core.py tests/test_regressions.py tests/test_ui.py
git commit -m "fix: deduplicate expanded adjacent pages, support grouped citations, preserve follow-up intent, and stabilize UI tests"
```

---

### Task 5: 2-Tier Academic Evaluation Suite (`eval/`) + Offline Unit Tests

**Files:**
- Create: `eval/unanswerable_seed.jsonl`
- Create: `eval/eval_retrieval.py`
- Modify: `eval/generate_dataset.py`
- Modify: `eval/run_eval.py`
- Modify: `eval/README.md`
- Create: `tests/test_eval.py`

**Interfaces:**
- Consumes: `src.index.RetrievalIndex`, `src.retrieval.retrieve`, `src.reranking.rerank`, `src.rag.answer_question`, `src.chunking.normalize_vi`, `src.chunking.tokenize_vi`
- Produces:
  - `eval/eval_retrieval.py`:
    - `match_reference_pages(reference_contexts: list[str], pages_by_doc: dict[str, list[PageText]]) -> tuple[str, list[int]]`
    - `score_retrieval_sample(results: list[SearchResult], expected_doc_id: str, expected_pages: list[int], ks: tuple[int, ...] = (1, 3, 5, 10)) -> dict[str, float]`
    - `sweep_refusal_thresholds(answerable_scores: list[float], unanswerable_scores: list[float], thresholds: list[float]) -> list[dict]`
  - `eval/dataset_eval.jsonl` schema: `{"user_input", "reference", "reference_contexts", "expected_doc_id", "expected_source", "expected_pages", "answerable"}`
  - `eval/results/retrieval_ablation.json` & `eval/results/retrieval_ablation.md`
  - `eval/results/summary.json` (Tier 2 Ragas + citation validity + refusal accuracy + p50/p95 latency + tokens)

- [ ] **Step 1: Write failing offline unit tests in `tests/test_eval.py`**

Create `tests/test_eval.py` testing:
1. `test_score_retrieval_sample_computes_hit_recall_mrr_ndcg`: verifies exact `hit@1/3/5/10`, `recall@1/3/5/10`, `mrr@10`, `ndcg@10` with deduplicated `(doc_id, page)` hits (including multi-page chunks and duplicate chunks from the same page not double-counting DCG).
2. `test_match_reference_pages_handles_single_and_cross_page_contexts`: verifies a context spanning the end of page 10 and start of page 11 resolves to `(doc_id, [10, 11])`.
3. `test_sweep_refusal_thresholds_identifies_best_f1_threshold`: verifies precision, recall, F1, false_refusal_rate, and optimal threshold selection separating answerable `[0.7, 0.8, 0.9]` from unanswerable `[0.1, 0.2, 0.3]`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_eval.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'eval.eval_retrieval'`)

- [ ] **Step 3: Implement `eval/unanswerable_seed.jsonl`, `eval/eval_retrieval.py`, and update `eval/generate_dataset.py`, `eval/run_eval.py`, `eval/README.md`**

- Create `eval/unanswerable_seed.jsonl` with 12 Vietnamese academic questions clearly outside the 5 courses (e.g., quantum computing hardware, molecular genetics CRISPR, Android Jetpack Compose, blockchain consensus, etc.) formatted as `{"user_input": "...", "reference": "", "reference_contexts": [], "expected_doc_id": "", "expected_source": "", "expected_pages": [], "answerable": false}`.
- Create `eval/eval_retrieval.py`:
  - Implement `match_reference_pages`, `score_retrieval_sample`, `sweep_refusal_thresholds`, and CLI `main()` loading `eval/dataset_eval.jsonl` + `eval/index` + `eval/qdrant`.
  - Run ablation across `("bm25", "dense", "rrf", "weighted", "adaptive")` × `(False, True)` for `use_reranker` (skipping reranker if `--no-rerank` flag is passed), computing mean `Hit@1/3/5/10`, `Recall@1/3/5/10`, `MRR@10`, `nDCG@10`, and `avg_latency_ms`.
  - Run refusal threshold sweep on `rrf + reranker` across `[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]` (and finer steps around best), writing `eval/results/retrieval_ablation.json` and a readable Markdown table in `eval/results/retrieval_ablation.md`.
- Update `eval/generate_dataset.py`:
  - Read `chunking` from `configs/default.yaml`, build index using pure-API embeddings, recover exact `(expected_doc_id, expected_pages)` per Ragas sample using `match_reference_pages` (falling back to excerpt pages only if zero overlap), set `answerable: true`, append `eval/unanswerable_seed.jsonl`, and write `eval/dataset_eval.jsonl`.
- Update `eval/run_eval.py`:
  - Load `eval/dataset_eval.jsonl`, run `rag.answer_question` on every sample, compute Ragas 4 metrics on `answerable=True` samples, and compute deterministic metrics across all samples (`valid_citation_rate`, `refusal_accuracy`, `false_refusal_rate`, `retrieval_ms_p50/p95`, `generation_ms_p50/p95`, `avg_prompt_tokens`, `avg_completion_tokens`), saving to `eval/results/summary.json`.
- Update `eval/README.md` with clear instructions for Tier 1 (`eval/eval_retrieval.py`) and Tier 2 (`eval/run_eval.py`).

- [ ] **Step 4: Run all offline tests**

Run: `.venv/bin/python -m pytest -v`
Expected: 100% PASS

- [ ] **Step 5: Commit**

```bash
git add eval/unanswerable_seed.jsonl eval/eval_retrieval.py eval/generate_dataset.py eval/run_eval.py eval/README.md tests/test_eval.py
git commit -m "feat(eval): add 2-tier academic evaluation suite (IR ablation, refusal sweep, Ragas)"
```

---

### Task 6: Live 2-Tier Evaluation Execution & `refusal_threshold` Calibration

**Files:**
- Modify: `configs/default.yaml` (calibrated `refusal_threshold`)
- Output (verify & preserve summary artifacts): `eval/results/retrieval_ablation.md`, `eval/results/retrieval_ablation.json`, `eval/results/summary.json`

**Interfaces:**
- Consumes: `.env` live credentials (`LLM_*`, `EMBEDDING_*`, `RERANK_*`), 5 source PDFs in `data/`
- Produces: Calibrated `refusal_threshold` in `configs/default.yaml` and verified live evaluation results

- [ ] **Step 1: Verify `.env` has required API credentials and source PDFs exist**

Run: `.venv/bin/python -c "from dotenv import load_dotenv; import os; load_dotenv(); print({k: bool(os.getenv(k)) for k in ['LLM_API_KEY','LLM_MODEL','EMBEDDING_API_KEY','EMBEDDING_MODEL','RERANK_API_KEY']})"`
Expected: `LLM_API_KEY`, `LLM_MODEL`, `EMBEDDING_API_KEY`, `EMBEDDING_MODEL` are `True` (`RERANK_API_KEY` optional if `EMBEDDING_API_KEY` is OpenRouter).

- [ ] **Step 2: Generate fresh benchmark dataset & eval index**

Run: `.venv/bin/python -u eval/generate_dataset.py`
Expected: Exits 0, writes `eval/dataset_eval.jsonl` with 25 answerable samples (exact page provenance) + 12 unanswerable samples.

- [ ] **Step 3: Run Tier 1 Retrieval Ablation & Refusal Threshold Sweep**

Run: `.venv/bin/python -u eval/eval_retrieval.py`
Expected: Exits 0, writes `eval/results/retrieval_ablation.json` and `eval/results/retrieval_ablation.md`, prints best `refusal_threshold` for `rrf + reranker`.

- [ ] **Step 4: Calibrate `refusal_threshold` in `configs/default.yaml` and run Tier 2 Ragas Evaluation**

Update `retrieval.refusal_threshold` in `configs/default.yaml` to the optimal threshold from Step 3, then run:
`.venv/bin/python -u eval/run_eval.py`
Expected: Exits 0, writes `eval/results/summary.json` with 4 Ragas metrics + citation validity + refusal accuracy + latency/token stats.

- [ ] **Step 5: Run full offline test suite and commit calibrated config & summary reports**

Run: `.venv/bin/python -m pytest -q`
Expected: 100% PASS
```bash
git add configs/default.yaml
git commit -m "chore: calibrate refusal_threshold from Tier-1 eval sweep"
```
(Note: check `.gitignore` before adding any `eval/results/` summary files — only commit `eval/results/retrieval_ablation.md` / `eval/results/summary.json` if not ignored or if explicitly desired.)
