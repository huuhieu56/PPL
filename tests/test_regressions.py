from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

from src.chunking import build_hierarchy
from src.corpus import build_corpus
from src.documents import PageText, extract_document
from src.config import load_settings
from src.storage import Database
from src.ui import citation_label, stage_uploads
from src.models import RagConfig
import src.rag as rag
from src.corpus import index_corpus, remove_document


def test_docx_locator_independent_of_course_type():
    assert "đoạn 2" in citation_label(
        {"number": 1, "doc_id": "a", "page": 2, "source_type": "textbook"},
        {"a": "biology.docx"},
    )


def test_columns_read_column_before_next_column(tmp_path):
    path = tmp_path / "columns.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    for i in range(4):
        page.insert_text((30, 50 + i * 25), f"LEFT{i}")
        page.insert_text((320, 50 + i * 25), f"RIGHT{i}")
    doc.save(path)
    text = extract_document(path)[0].text
    assert text.index("LEFT3") < text.index("RIGHT0")


def test_empty_rejected_before_saving_corpus(tmp_path):
    path = tmp_path / "blank.pdf"
    doc = pymupdf.open()
    doc.new_page()
    doc.save(path)
    settings = load_settings(tmp_path)
    db = Database(settings.db_path)
    db.initialize()
    with pytest.raises(ValueError, match="không có nội dung"):
        build_corpus([path], {str(path): {"course": "test", "source_type": "textbook"}}, settings, {"chunk_tokens": 450, "overlap_tokens": 75})
    assert not db.list_documents()


def test_same_basename_preserves_both_uploads(tmp_path):
    class Upload:
        def __init__(self, content):
            self.name = "same.pdf"
            self.content = content

        def getvalue(self):
            return self.content

    first, second = stage_uploads([Upload(b"one"), Upload(b"two")], tmp_path)
    assert first != second
    assert first.name == second.name == "same.pdf"
    assert first.read_bytes() == b"one" and second.read_bytes() == b"two"


def test_followup_question_retrieves_with_conversation_context(monkeypatch):
    searched = []
    monkeypatch.setattr(rag, "retrieve", lambda query, index, config: searched.append(query) or [])
    client = SimpleNamespace(invoke=lambda messages, **kwargs: SimpleNamespace(text="Định nghĩa quang hợp trong sách Sinh học"))
    result = rag.answer_question(
        "Giải thích ý đó", object(), RagConfig(), client, "test-model",
        history=[{"query": "Quang hợp là gì?", "answer": "Quang hợp là quá trình..."}],
    )
    assert searched == ["Định nghĩa quang hợp trong sách Sinh học"]
    assert result.refused


def test_repeated_slide_title_keeps_separate_source_blocks():
    pages = [PageText(1, "Khái niệm", "Định nghĩa A"), PageText(2, "Khái niệm", "Định nghĩa B")]
    chunks, nodes = build_hierarchy(
        pages, doc_id="slide-deck", course="Bất kỳ", source_type="slide",
        file_type="pptx", chunk_tokens=100, overlap_tokens=0,
    )
    assert len(chunks) == 2
    assert len({chunk.parent_id for chunk in chunks}) == 2
    assert {chunk.page for chunk in chunks} == {1, 2}
    assert len([node for node in nodes if node["kind"] == "section"]) == 1


def test_failed_index_does_not_publish_corpus(tmp_path, monkeypatch):
    monkeypatch.setenv("EMBEDDING_API_KEY", "test-key")
    path = tmp_path / "lesson.pdf"
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((50, 50), "Bài học Sinh học: tế bào là đơn vị cấu trúc của cơ thể.")
    document.save(path)
    settings = load_settings(tmp_path)
    db = Database(settings.db_path)
    db.initialize()

    def fail_index(*args, **kwargs):
        raise RuntimeError("Qdrant unavailable")

    monkeypatch.setattr("src.corpus.RetrievalIndex.build", fail_index)
    with pytest.raises(RuntimeError, match="Qdrant unavailable"):
        index_corpus(
            [path], {str(path): {"course": "Sinh học", "source_type": "textbook"}},
            settings, db, {"chunk_tokens": 100, "overlap_tokens": 0},
            {"tokenizer": "whitespace", "embedding_model": "test"},
        )
    assert db.get_active_corpus() is None
    assert db.list_documents() == []


def test_remove_document_rebuilds_active_corpus_and_deletes_its_data(tmp_path, monkeypatch):
    from qdrant_client import QdrantClient

    monkeypatch.setenv("EMBEDDING_API_KEY", "test-key")
    client = QdrantClient(":memory:")
    monkeypatch.setattr("src.index.make_qdrant_client", lambda: client)
    monkeypatch.setattr("src.index.embed_documents", lambda texts, *_args: [[1.0, 0.0] for _ in texts])
    settings = load_settings(tmp_path)
    db = Database(settings.db_path)
    db.initialize()
    staging = settings.data_dir / "raw" / "staging"
    files = []
    for number in (1, 2):
        path = staging / str(number) / f"lesson-{number}.pdf"
        path.parent.mkdir(parents=True)
        document = pymupdf.open()
        page = document.new_page()
        page.insert_text((50, 50), f"Lesson {number}: cells and tissues in biology.")
        document.save(path)
        files.append(path)
    metadata = {str(path): {"course": "Sinh học", "source_type": "textbook"} for path in files}
    chunking = {"chunk_tokens": 100, "overlap_tokens": 0}
    retrieval = {"tokenizer": "whitespace", "embedding_model": "test"}
    old = index_corpus(files, metadata, settings, db, chunking, retrieval)
    removed_id = next(item["doc_id"] for item in db.list_documents() if item["filename"] == files[0].name)

    remove_document(removed_id, settings, db, chunking, retrieval)

    active = db.get_active_corpus()
    assert active["version_id"] != old.version_id
    assert [item["filename"] for item in db.list_documents()] == [files[1].name]
    assert not files[0].exists() and files[1].exists()
    assert not client.collection_exists(f"ppl_{old.version_id}")
    assert client.count(f"ppl_{active['version_id']}", exact=True).count == active["chunk_count"]
    assert not (settings.data_dir / "processed" / old.version_id).exists()
    assert not (settings.data_dir / "indexes" / old.version_id).exists()

    remaining_id = db.list_documents()[0]["doc_id"]
    remove_document(remaining_id, settings, db, chunking, retrieval)
    assert db.get_active_corpus() is None
    assert db.list_documents() == []
    assert not files[1].exists()
    assert not client.collection_exists(f"ppl_{active['version_id']}")


def test_chat_history_is_private_to_its_owner(tmp_path):
    db = Database(tmp_path / "app.db")
    db.initialize()
    db.start_chat_session("session-1", "student-a", "corpus-1")
    with pytest.raises(PermissionError):
        db.save_message({"session_id": "session-1", "username": "student-b", "query": "Q", "answer": "A"})
    db.save_message({"session_id": "session-1", "username": "student-a", "query": "Q", "answer": "A"})
    assert db.chat_turns("session-1", "student-b") == []
    assert len(db.chat_turns("session-1", "student-a")) == 1
    db.start_chat_session("scoped", "student-a", "corpus-1", ("d2", "d1"))
    assert [s["session_id"] for s in db.list_chat_sessions("student-a", "corpus-1")] == ["session-1"]
    assert [s["session_id"] for s in db.list_chat_sessions("student-a", "corpus-1", ("d1", "d2"))] == ["scoped"]


@pytest.mark.parametrize("text", ["", "Tự bịa một đáp án.", "Đáp án [99].", "Đáp án [99, 100].", rag.REFUSAL_TEXT])
def test_generated_answer_without_valid_source_is_refused(monkeypatch, text):
    from src.models import Chunk, SearchResult
    chunk = Chunk("c1", "d1", "Sinh học", "textbook", 1, "", "Tế bào là đơn vị cấu trúc.")
    monkeypatch.setattr(rag, "retrieve", lambda *_args: [SearchResult(chunk, 1.0, 1, "dense")])
    client = SimpleNamespace(invoke=lambda *_args, **_kwargs: SimpleNamespace(text=text, usage_metadata={}))
    answer = rag.answer_question("Tế bào là gì?", SimpleNamespace(expand_chunk=lambda c, _n: c), RagConfig(use_reranker=False), client, "test")
    assert answer.refused and answer.text == rag.REFUSAL_TEXT and not answer.citations


def test_documents_extract_normalizes_nfd_to_nfc(tmp_path):
    import unicodedata
    from docx import Document
    from pptx import Presentation

    nfd_heading = unicodedata.normalize("NFD", "Chương 1: Tế bào")
    nfd_body = unicodedata.normalize("NFD", "Tế bào là đơn vị cơ bản.")

    docx_path = tmp_path / "nfd.docx"
    doc = Document()
    doc.add_heading(nfd_heading, level=1)
    doc.add_paragraph(nfd_body)
    doc.save(docx_path)
    docx_pages = extract_document(docx_path)
    assert docx_pages[0].section == unicodedata.normalize("NFC", nfd_heading)
    assert docx_pages[0].text == unicodedata.normalize("NFC", nfd_body)

    pptx_path = tmp_path / "nfd.pptx"
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[1])
    slide.shapes.title.text = nfd_heading
    slide.placeholders[1].text = nfd_body
    deck.save(pptx_path)
    pptx_pages = extract_document(pptx_path)
    assert pptx_pages[0].section == unicodedata.normalize("NFC", nfd_heading)
    assert pptx_pages[0].text == unicodedata.normalize("NFC", f"{nfd_heading}\n{nfd_body}")

    pdf_path = tmp_path / "nfd.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Te bao")
    pdf.set_toc([[1, nfd_heading, 1]])
    pdf.save(pdf_path)
    pdf.close()
    pdf_pages = extract_document(pdf_path)
    assert pdf_pages[0].section == unicodedata.normalize("NFC", nfd_heading)
    assert pdf_pages[0].text == unicodedata.normalize("NFC", pdf_pages[0].text)


def test_corpus_v11_uses_chunk_words_and_invalidates_v10_cache(tmp_path):
    import json
    from docx import Document

    path = tmp_path / "lesson.docx"
    doc = Document()
    doc.add_heading("Mục 1", level=1)
    doc.add_paragraph("Nội dung bài học về tế bào.")
    doc.save(path)

    settings = load_settings(tmp_path)
    config = {"chunk_words": 450, "overlap_words": 75}
    first = build_corpus(
        [path],
        {str(path): {"course": "Sinh học", "source_type": "docx"}},
        settings,
        config,
    )
    manifest = json.loads((first.chunks_path.parent / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["chunking"] == "hierarchical-v12"
    first_chunk_text = json.loads(first.chunks_path.read_text(encoding="utf-8").splitlines()[0])["text"]
    assert "[Đoạn" not in first_chunk_text
    assert "Sinh học" in first_chunk_text

    # Simulate an older hierarchical-v10 directory with legacy prefixed text; v11 must NOT reuse it.
    v10_dir = tmp_path / "v10_prev"
    v10_dir.mkdir()
    legacy_chunk = json.loads(first.chunks_path.read_text(encoding="utf-8").splitlines()[0])
    legacy_chunk["text"] = "Mục 1\n[Đoạn 1] Nội dung cũ"
    (v10_dir / "chunks.jsonl").write_text(json.dumps(legacy_chunk, ensure_ascii=False) + "\n", encoding="utf-8")
    (v10_dir / "hierarchy.jsonl").write_text(first.hierarchy_path.read_text(encoding="utf-8"), encoding="utf-8")
    (v10_dir / "manifest.json").write_text(
        json.dumps({"documents": manifest["documents"], "config": config, "chunking": "hierarchical-v10"}, ensure_ascii=False),
        encoding="utf-8",
    )

    rebuilt = build_corpus(
        [path],
        {str(path): {"course": "Sinh học", "source_type": "docx"}},
        settings,
        config,
        previous_dir=v10_dir,
    )
    rebuilt_text = json.loads(rebuilt.chunks_path.read_text(encoding="utf-8").splitlines()[0])["text"]
    assert "[Đoạn" not in rebuilt_text
    assert "Nội dung bài học về tế bào." in rebuilt_text


def test_adaptive_alpha_matches_hyphenated_code_and_nfd_vietnamese_idf():
    import unicodedata
    from src.retrieval import adaptive_alpha

    idf = {"cs-101": 2.5, "mã": 1.8, "môn": 0.2}
    nfd_query = unicodedata.normalize("NFD", "Mã môn CS-101?")
    alpha, signals = adaptive_alpha(nfd_query, alpha0=0.5, beta=0.3, idf=idf)
    assert signals["max_idf"] == 1.0
    assert alpha > 0.5


def test_index_corpus_reuses_vectors_and_cleans_old_version_and_does_not_reuse_on_model_change(tmp_path, monkeypatch):
    from qdrant_client import QdrantClient

    monkeypatch.setenv("EMBEDDING_API_KEY", "test-key")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "https://embeddings.example/v1")
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    client = QdrantClient(":memory:")
    monkeypatch.setattr("src.index.make_qdrant_client", lambda: client)

    embedded_batches = []
    monkeypatch.setattr(
        "src.index.embed_documents",
        lambda texts, _model: embedded_batches.append(list(texts)) or [[1.0, 0.0] for _ in texts],
    )

    settings = load_settings(tmp_path)
    db = Database(settings.db_path)
    db.initialize()

    doc1 = tmp_path / "doc1.pdf"
    pdf1 = pymupdf.open()
    pdf1.new_page().insert_text((50, 50), "Noi dung bai hoc mot ve toan hoc co ban.")
    pdf1.save(doc1)
    pdf1.close()

    doc2 = tmp_path / "doc2.pdf"
    pdf2 = pymupdf.open()
    pdf2.new_page().insert_text((50, 50), "Noi dung bai hoc hai ve vat ly dai cuong.")
    pdf2.save(doc2)
    pdf2.close()

    chunking = {"chunk_tokens": 100, "overlap_tokens": 0}
    retrieval = {"tokenizer": "whitespace", "embedding_model": "model-a"}

    # Build v1 with doc1 only
    v1 = index_corpus(
        [doc1],
        {str(doc1): {"course": "Toán", "source_type": "textbook"}},
        settings, db, chunking, retrieval,
    )
    assert len(embedded_batches) == 1
    assert len(embedded_batches[0]) == v1.chunk_count

    # Build v2 adding doc2: should reuse doc1 vectors and only embed doc2 chunks,
    # and clean up v1 collection, disk dirs, and DB row.
    v2 = index_corpus(
        [doc1, doc2],
        {
            str(doc1): {"course": "Toán", "source_type": "textbook"},
            str(doc2): {"course": "Vật lý", "source_type": "textbook"},
        },
        settings, db, chunking, retrieval,
    )
    assert len(embedded_batches) == 2
    assert len(embedded_batches[1]) == v2.chunk_count - v1.chunk_count
    assert all("vat ly" in text for text in embedded_batches[1])
    assert not client.collection_exists(f"ppl_{v1.version_id}")
    assert not (settings.data_dir / "processed" / v1.version_id).exists()
    assert not (settings.data_dir / "indexes" / v1.version_id).exists()
    assert db.list_corpus_versions() == [v2.version_id]
    assert client.count(f"ppl_{v2.version_id}", exact=True).count == v2.chunk_count

    # Change EMBEDDING_MODEL: must NOT reuse vectors from v2, must re-embed all chunks.
    monkeypatch.setenv("EMBEDDING_MODEL", "model-b")
    v3 = index_corpus(
        [doc1, doc2],
        {
            str(doc1): {"course": "Toán", "source_type": "textbook"},
            str(doc2): {"course": "Vật lý", "source_type": "textbook"},
        },
        settings, db, chunking, retrieval,
    )
    assert v3.version_id != v2.version_id
    assert len(embedded_batches) == 3
    assert len(embedded_batches[2]) == v3.chunk_count
    assert not client.collection_exists(f"ppl_{v2.version_id}")
    assert not (settings.data_dir / "processed" / v2.version_id).exists()
    assert not (settings.data_dir / "indexes" / v2.version_id).exists()
    assert db.list_corpus_versions() == [v3.version_id]


def test_index_corpus_atomic_rollback_with_reuse_collection(tmp_path, monkeypatch):
    from qdrant_client import QdrantClient

    monkeypatch.setenv("EMBEDDING_API_KEY", "test-key")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "https://embeddings.example/v1")
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    client = QdrantClient(":memory:")
    monkeypatch.setattr("src.index.make_qdrant_client", lambda: client)
    monkeypatch.setattr(
        "src.index.embed_documents",
        lambda texts, _model: [[1.0, 0.0] for _ in texts],
    )

    settings = load_settings(tmp_path)
    db = Database(settings.db_path)
    db.initialize()

    doc1 = tmp_path / "doc1.pdf"
    pdf1 = pymupdf.open()
    pdf1.new_page().insert_text((50, 50), "Noi dung bai hoc mot.")
    pdf1.save(doc1)
    pdf1.close()

    doc2 = tmp_path / "doc2.pdf"
    pdf2 = pymupdf.open()
    pdf2.new_page().insert_text((50, 50), "Noi dung bai hoc hai.")
    pdf2.save(doc2)
    pdf2.close()

    chunking = {"chunk_tokens": 100, "overlap_tokens": 0}
    retrieval = {"tokenizer": "whitespace", "embedding_model": "model-a"}

    v1 = index_corpus(
        [doc1],
        {str(doc1): {"course": "Toán", "source_type": "textbook"}},
        settings, db, chunking, retrieval,
    )
    meta_map = {
        str(doc1): {"course": "Toán", "source_type": "textbook"},
        str(doc2): {"course": "Vật lý", "source_type": "textbook"},
    }

    # Case 1: embed_documents fails mid-build while reuse_collection is set
    retrieve_calls = []
    original_retrieve = client.retrieve

    def spy_retrieve(collection_name, *args, **kwargs):
        retrieve_calls.append(collection_name)
        return original_retrieve(collection_name, *args, **kwargs)

    monkeypatch.setattr(client, "retrieve", spy_retrieve)
    monkeypatch.setattr(
        "src.index.embed_documents",
        lambda _texts, _model: (_ for _ in ()).throw(RuntimeError("embed API down")),
    )
    with pytest.raises(RuntimeError, match="embed API down"):
        index_corpus([doc1, doc2], meta_map, settings, db, chunking, retrieval)

    assert retrieve_calls == [f"ppl_{v1.version_id}"]
    assert db.get_active_corpus()["version_id"] == v1.version_id
    assert db.list_corpus_versions() == [v1.version_id]
    assert client.collection_exists(f"ppl_{v1.version_id}")
    assert client.count(f"ppl_{v1.version_id}", exact=True).count == v1.chunk_count
    assert (settings.data_dir / "processed" / v1.version_id).is_dir()
    assert (settings.data_dir / "indexes" / v1.version_id).is_dir()
    assert [c.name for c in client.get_collections().collections] == [f"ppl_{v1.version_id}"]

    # Case 2: upsert fails mid-build while reuse_collection is set
    monkeypatch.setattr(
        "src.index.embed_documents",
        lambda texts, _model: [[1.0, 0.0] for _ in texts],
    )
    monkeypatch.setattr(
        client,
        "upsert",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("upsert failed")),
    )
    with pytest.raises(RuntimeError, match="upsert failed"):
        index_corpus([doc1, doc2], meta_map, settings, db, chunking, retrieval)

    assert retrieve_calls == [f"ppl_{v1.version_id}", f"ppl_{v1.version_id}"]

    assert db.get_active_corpus()["version_id"] == v1.version_id
    assert db.list_corpus_versions() == [v1.version_id]
    assert client.collection_exists(f"ppl_{v1.version_id}")
    assert client.count(f"ppl_{v1.version_id}", exact=True).count == v1.chunk_count
    assert (settings.data_dir / "processed" / v1.version_id).is_dir()
    assert (settings.data_dir / "indexes" / v1.version_id).is_dir()
    assert [c.name for c in client.get_collections().collections] == [f"ppl_{v1.version_id}"]


def test_sqlite_enables_wal_mode(tmp_path):
    db = Database(tmp_path / "wal.db")
    db.initialize()
    with db._connect() as connection:
        mode = connection.execute("PRAGMA journal_mode").fetchone()[0]
    assert str(mode).lower() == "wal"


def test_followup_preserves_original_query_and_counts_rewrite_tokens(monkeypatch):
    from src.models import Chunk, SearchResult

    chunk1 = Chunk("c1", "d1", "Sinh học", "slide", 1, "Quang hợp", "Quang hợp gồm pha sáng và pha tối.")
    chunk2 = Chunk("c2", "d1", "Sinh học", "slide", 2, "Quang hợp", "Pha sáng tạo ATP và NADPH.")
    searched = []
    monkeypatch.setattr(
        rag,
        "retrieve",
        lambda query, _index, _config: searched.append(query) or [
            SearchResult(chunk1, 0.9, 1, "rrf"),
            SearchResult(chunk2, 0.8, 2, "rrf"),
        ],
    )
    prompts = []

    def invoke(messages, **kwargs):
        run_name = (kwargs.get("config") or {}).get("run_name")
        if run_name == "rewrite_followup":
            return SimpleNamespace(
                text="Quá trình quang hợp gồm những pha nào",
                usage_metadata={"input_tokens": 12, "output_tokens": 7},
            )
        prompts.append(messages[1]["content"])
        return SimpleNamespace(
            text="| Pha | Mô tả |\n|---|---|\n| Sáng | Tạo ATP [1; 2] |",
            usage_metadata={"input_tokens": 40, "output_tokens": 15},
        )

    client = SimpleNamespace(invoke=invoke)
    answer = rag.answer_question(
        "Tóm tắt ý đó thành bảng",
        SimpleNamespace(expand_chunk=lambda c, _n: c),
        RagConfig(use_reranker=False),
        client,
        "test-model",
        history=[{"query": "Quang hợp là gì?", "answer": "Quang hợp là quá trình tổng hợp chất hữu cơ."}],
    )
    assert searched == ["Quá trình quang hợp gồm những pha nào"]
    assert "Tóm tắt ý đó thành bảng" in prompts[0]
    assert "Quá trình quang hợp gồm những pha nào" in prompts[0]
    assert answer.prompt_tokens == 52
    assert answer.completion_tokens == 22
    assert not answer.refused
    assert [c["number"] for c in answer.citations] == [1, 2]


def test_grouped_citations_in_answer_question_mixed_and_invalid(monkeypatch):
    from src.models import Chunk, SearchResult

    r1 = SearchResult(Chunk("c1", "d1", "Sinh học", "slide", 1, "", "Ý một."), 0.9, 1, "rrf")
    r2 = SearchResult(Chunk("c2", "d1", "Sinh học", "slide", 2, "", "Ý hai."), 0.8, 2, "rrf")
    monkeypatch.setattr(rag, "retrieve", lambda *_args: [r1, r2])
    index = SimpleNamespace(expand_chunk=lambda c, _n: c)

    mixed = rag.answer_question(
        "Hỏi", index, RagConfig(use_reranker=False),
        SimpleNamespace(invoke=lambda *_a, **_kw: SimpleNamespace(text="Kết quả [1, 99].", usage_metadata={})),
        "test",
    )
    assert not mixed.refused and mixed.text == "Kết quả [1]."
    assert [c["number"] for c in mixed.citations] == [1]

    semi = rag.answer_question(
        "Hỏi", index, RagConfig(use_reranker=False),
        SimpleNamespace(invoke=lambda *_a, **_kw: SimpleNamespace(text="Kết quả [1; 2].", usage_metadata={})),
        "test",
    )
    assert not semi.refused and semi.text == "Kết quả [1, 2]."
    assert [c["number"] for c in semi.citations] == [1, 2]
