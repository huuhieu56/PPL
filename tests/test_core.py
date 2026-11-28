import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from pptx import Presentation
from pptx.util import Inches, Pt
from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
import pymupdf

from src.config import load_settings
from src.chunking import build_hierarchy, validate_hierarchy
from src.corpus import build_corpus
from src.documents import PageText, extract_document, usable_ocr
from src.models import Chunk, RagConfig, SearchResult
from src.rag import answer_question
from src.reranking import rerank
from src.retrieval import adaptive_alpha, fuse_weighted, minmax_scores, retrieve
from src.storage import Database


def test_foundation_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-persisted")
    settings = load_settings(tmp_path)
    assert "must-not-be-persisted" not in repr(settings)
    db = Database(settings.db_path)
    db.initialize()
    db.save_rag_config("demo", RagConfig(method="rrf", use_reranker=False))

    saved = db.list_rag_configs()
    assert saved[0]["name"] == "demo"
    assert saved[0]["config"]["method"] == "rrf"
    assert "must-not-be-persisted" not in json.dumps(saved)


def test_interactive_default_uses_hybrid_with_reranker():
    assert RagConfig().method == "rrf"
    assert RagConfig().use_reranker is True


def test_greeting_does_not_start_retrieval_or_llm(monkeypatch):
    monkeypatch.setattr("src.rag.retrieve", lambda *_args: (_ for _ in ()).throw(AssertionError("retrieval called")))
    answer = answer_question("hi", object(), RagConfig(), object(), "unused")
    assert "hỏi" in answer.text.lower()
    assert answer.citations == []


def test_rag_uses_expanded_parent_context_and_cites_its_full_span(monkeypatch):
    leaf = Chunk("leaf", "doc", "Môn học", "slide", 1, "Bài 1", "Câu mở đầu", 1, "parent", 0, 3)
    monkeypatch.setattr("src.rag.retrieve", lambda *_args: [SearchResult(leaf, 0.8, 1, "dense")])

    class Index:
        def expand_chunk(self, chunk, max_words):
            assert chunk.chunk_id == "leaf" and max_words == 20
            return replace(chunk, text="Câu mở đầu. Nội dung bổ sung ở trang sau.", page_end=2)

    class Completions:
        def invoke(self, messages, **kwargs):
            assert "Nội dung bổ sung ở trang sau" in messages[1]["content"]
            return SimpleNamespace(text="Trả lời [1].", usage_metadata=None)

    client = Completions()
    answer = answer_question("Hỏi về bài 1", Index(), RagConfig(context_parent_words=20, use_reranker=False), client, "test")
    assert answer.citations[0]["page_end"] == 2
    assert "Nội dung bổ sung" in answer.citations[0]["text"]


def test_rag_does_not_repeat_overlapping_parent_context(monkeypatch):
    first = Chunk("a", "d1", "M", "slide", 1, "Mục", "A", 1, "parent", 0, 5)
    second = Chunk("b", "d1", "M", "slide", 2, "Mục", "B", 2, "parent", 4, 9)
    third = Chunk("c", "d2", "M", "slide", 3, "Mục khác", "C", 3, "other", 0, 5)
    monkeypatch.setattr("src.rag.retrieve", lambda *_args: [SearchResult(chunk, 1.0 - rank / 10, rank, "dense") for rank, chunk in enumerate((first, second, third), 1)])

    class Index:
        def expand_chunk(self, chunk, _budget):
            return replace(chunk, text="A B" if chunk.parent_id == "parent" else "C", word_start=0, word_end=10)

    class Completions:
        def invoke(self, messages, **kwargs):
            prompt = messages[1]["content"]
            assert prompt.count("Tài liệu: d1") == 1
            assert prompt.count("Tài liệu: d2") == 1
            return SimpleNamespace(text="Kết quả [1] [2].", usage_metadata=None)

    answer = answer_question("Hỏi", Index(), RagConfig(context_k=2, use_reranker=False), Completions(), "test")
    assert [citation["chunk_id"] for citation in answer.citations] == ["a", "c"]


def test_reranker_api_orders_candidates_and_rejects_invalid_indices(monkeypatch):
    import io
    import pytest

    monkeypatch.delenv("RERANK_API_KEY", raising=False)
    monkeypatch.delenv("RERANK_BASE_URL", raising=False)
    monkeypatch.delenv("RERANK_MODEL", raising=False)
    monkeypatch.setenv("EMBEDDING_API_KEY", "test-key")
    candidates = [SearchResult(Chunk(key, "d", "M", "slide", 1, "", key), 1.0, rank, "rrf") for rank, key in enumerate(("a", "b"), 1)]
    items = [{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.1}]

    def respond(request, timeout):
        assert request.full_url == "https://openrouter.ai/api/v1/rerank"
        payload = json.loads(request.data)
        assert payload["documents"] == ["a", "b"] and payload["top_n"] == 2
        assert payload["model"] == "voyageai/rerank-2.5-lite" and timeout == 30
        return io.BytesIO(json.dumps({"results": items}).encode())

    monkeypatch.setattr("src.reranking.urlopen", respond)
    ranked, _ = rerank("question", candidates)
    assert [result.chunk.chunk_id for result in ranked] == ["b", "a"]
    assert [result.rank for result in ranked] == [1, 2]
    items[0]["index"] = 0
    with pytest.raises(ValueError, match="indices"):
        rerank("question", candidates)
    monkeypatch.delenv("EMBEDDING_API_KEY")
    with pytest.raises(ValueError, match="EMBEDDING_API_KEY"):
        rerank("question", candidates)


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


def test_rerank_retries_transient_http_errors_with_backoff_and_fails_fast_on_400(monkeypatch):
    import io
    from urllib.error import HTTPError
    import pytest

    monkeypatch.setenv("RERANK_API_KEY", "rerank-secret")
    sleeps = []
    monkeypatch.setattr("src.reranking.time.sleep", sleeps.append)
    candidates = [SearchResult(Chunk("a", "d", "M", "slide", 1, "", "alpha"), 1.0, 1, "rrf")]
    attempts = 0

    def respond_retry(request, timeout):
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise HTTPError(request.full_url, 429, "Too Many Requests", {}, None)
        return io.BytesIO(json.dumps({"results": [{"index": 0, "relevance_score": 0.9}]}).encode())

    monkeypatch.setattr("src.reranking.urlopen", respond_retry)
    ranked, _ = rerank("alpha", candidates)
    assert attempts == 3
    assert sleeps == [0.5, 1.0]
    assert ranked[0].score == 0.9

    bad_attempts = 0

    def respond_bad_request(request, timeout):
        nonlocal bad_attempts
        bad_attempts += 1
        raise HTTPError(request.full_url, 400, "Bad Request", {}, None)

    monkeypatch.setattr("src.reranking.urlopen", respond_bad_request)
    with pytest.raises(HTTPError):
        rerank("alpha", candidates)
    assert bad_attempts == 1


def test_ingestion_preserves_source_and_reading_order(tmp_path):
    path = tmp_path / "lesson.pptx"
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[5])
    slide.shapes.title.text = "Bài 1"
    left = slide.shapes.add_textbox(Inches(1), Inches(2), Inches(3), Inches(1))
    right = slide.shapes.add_textbox(Inches(5), Inches(2), Inches(3), Inches(1))
    left.text = "Nội dung bên trái"
    right.text = "Nội dung bên phải"
    deck.save(path)

    pages = extract_document(path)
    assert pages[0].section == "Bài 1"
    assert pages[0].text.index("Bài 1") < pages[0].text.index("Nội dung bên trái")
    assert pages[0].text.index("Nội dung bên trái") < pages[0].text.index("Nội dung bên phải")

    chunks, _ = build_hierarchy(
        pages,
        doc_id="doc-1",
        course="AI101",
        source_type="slide",
        chunk_tokens=450,
        overlap_tokens=75,
    )
    assert chunks
    assert all(
        chunk.doc_id == "doc-1"
        and chunk.course == "AI101"
        and chunk.page == 1
        and chunk.text
        for chunk in chunks
    )

    settings = load_settings(tmp_path)
    db = Database(settings.db_path)
    db.initialize()
    result = build_corpus(
        [path],
        {str(path): {"course": "AI101", "source_type": "slide"}},
        settings,
        {"chunk_tokens": 450, "overlap_tokens": 75},
    )
    assert result.chunk_count == len(chunks)
    assert result.chunks_path.exists()
    assert db.get_active_corpus() is None
    assert build_corpus(
        [path],
        {str(path): {"course": "AI101", "source_type": "slide"}},
        settings,
        {"chunk_tokens": 450, "overlap_tokens": 75},
    ).version_id == result.version_id


def test_pptx_custom_textbox_title_and_slide_boundary(tmp_path):
    path = tmp_path / "custom.pptx"
    deck = Presentation()
    for number in (1, 2):
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        heading = slide.shapes.add_textbox(Inches(1), Inches(0.5), Inches(8), Inches(1))
        heading.text = f"Bài học {number}"
        heading.text_frame.paragraphs[0].runs[0].font.size = Pt(32)
        body = slide.shapes.add_textbox(Inches(1), Inches(2), Inches(8), Inches(1))
        body.text = f"Nội dung slide {number}"
        body.text_frame.paragraphs[0].runs[0].font.size = Pt(18)
    deck.save(path)

    pages = extract_document(path)
    assert [page.section for page in pages] == ["Bài học 1", "Bài học 2"]
    chunks, nodes = build_hierarchy(pages, doc_id="deck", course="Học tập", source_type="slide", file_type="pptx", chunk_tokens=50, overlap_tokens=0)
    assert {(chunk.page, chunk.page_end) for chunk in chunks} == {(1, 1), (2, 2)}
    validate_hierarchy(chunks, nodes)


def test_hierarchical_chunks_keep_slide_sources_separate_with_shared_section():
    pages = [
        PageText(1, "GIAO DỊCH", "GIAO DỊCH\nTính nguyên tử."),
        PageText(2, "GIAO DỊCH (Cont.)", "GIAO DỊCH (Cont.)\nTính nhất quán."),
        PageText(3, "CHỈ MỤC", "CHỈ MỤC\nCấu trúc B-tree."),
    ]
    chunks, _ = build_hierarchy(pages, doc_id="d", course="CSDL", source_type="slide", chunk_tokens=30, overlap_tokens=5)
    assert len(chunks) == 3
    assert [(chunk.page, chunk.page_end) for chunk in chunks] == [(1, 1), (2, 2), (3, 3)]
    assert [chunk.section for chunk in chunks] == ["GIAO DỊCH", "GIAO DỊCH", "CHỈ MỤC"]
    assert chunks[0].parent_id != chunks[1].parent_id


def test_chunk_citations_cover_only_pages_in_each_window():
    pages = [
        PageText(1, "Bài 1", "một hai ba bốn năm sáu"),
        PageText(2, "Bài 1", "bảy tám chín mười mười_một mười_hai"),
    ]
    chunks, _ = build_hierarchy(pages, doc_id="d", course="M", source_type="slide", chunk_tokens=8, overlap_tokens=2)
    assert (chunks[0].page, chunks[0].page_end) == (1, 1)
    assert (chunks[1].page, chunks[1].page_end) == (2, 2)
    assert (chunks[-1].page, chunks[-1].page_end) == (2, 2)


def test_chunking_preserves_paragraph_boundaries_until_a_paragraph_is_too_long():
    blocks = [
        PageText(1, "Unit 1", "alpha beta gamma delta"),
        PageText(2, "Unit 1", "epsilon zeta eta theta"),
        PageText(3, "Unit 1", "iota kappa lambda mu"),
    ]
    chunks, nodes = build_hierarchy(
        blocks, doc_id="d", course="Biology", source_type="docx",
        file_type="docx", chunk_tokens=8, overlap_tokens=3,
    )
    assert [(chunk.page, chunk.page_end) for chunk in chunks] == [(1, 2), (3, 3)]
    assert [chunk.word_start for chunk in chunks] == [0, 8]
    assert [chunk.word_end for chunk in chunks] == [8, 12]
    validate_hierarchy(chunks, nodes)


def test_docx_headings_and_tables_keep_reading_order(tmp_path):
    path = tmp_path / "book.docx"
    document = Document()
    document.add_heading("Chương 1", level=1)
    document.add_paragraph("Định nghĩa ban đầu")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Khái niệm"
    table.cell(0, 1).text = "Giải thích"
    document.add_heading("Mục 1.1", level=2)
    document.add_paragraph("Định nghĩa tiếp theo")
    document.save(path)

    blocks = extract_document(path)
    assert [block.text for block in blocks] == ["Định nghĩa ban đầu", "Khái niệm | Giải thích", "Định nghĩa tiếp theo"]
    assert [block.page for block in blocks] == [1, 2, 3]
    assert [block.section for block in blocks] == ["Chương 1", "Chương 1", "Chương 1 > Mục 1.1"]
    chunks, _ = build_hierarchy(blocks, doc_id="d", course="Lịch sử", source_type="docx", chunk_tokens=50, overlap_tokens=5)
    assert "[Đoạn 1]" not in chunks[0].text
    assert "[Trang" not in chunks[0].text
    assert "Định nghĩa ban đầu" in chunks[0].text


def test_docx_flat_heading_styles_keep_chapter_numbering_scope(tmp_path):
    path = tmp_path / "lecture.docx"
    document = Document()
    for title, body in (
        ("Chương 2", None),
        ("NỘI DUNG CHƯƠNG HAI", None),
        ("II. Mục cuối", "Cuối chương hai"),
        ("Chương 3", None),
        ("NỘI DUNG CHƯƠNG BA", "Dẫn nhập chương ba"),
        ("I. Mục đầu", "Đầu chương ba"),
    ):
        document.add_heading(title, level=1)
        if body:
            document.add_paragraph(body)
    document.add_heading("Chi tiết", level=2)
    document.add_paragraph("Nội dung chi tiết")
    bold_heading = document.add_paragraph()
    bold_heading.add_run("II. Mục tiếp theo").bold = True
    document.add_paragraph("Nội dung mục II")
    bold_heading = document.add_paragraph()
    bold_heading.add_run("1. Tiểu mục").bold = True
    document.add_paragraph("Nội dung tiểu mục")
    document.add_heading("KẾT LUẬN", level=1)
    document.add_paragraph("Tóm lược")
    document.save(path)

    pages = extract_document(path)
    assert [page.section for page in pages] == [
        "Chương 2: NỘI DUNG CHƯƠNG HAI > II. Mục cuối",
        "Chương 3: NỘI DUNG CHƯƠNG BA",
        "Chương 3: NỘI DUNG CHƯƠNG BA > I. Mục đầu",
        "Chương 3: NỘI DUNG CHƯƠNG BA > I. Mục đầu > Chi tiết",
        "Chương 3: NỘI DUNG CHƯƠNG BA > II. Mục tiếp theo",
        "Chương 3: NỘI DUNG CHƯƠNG BA > II. Mục tiếp theo > 1. Tiểu mục",
        "KẾT LUẬN",
    ]


def test_docx_numbering_infers_depth_without_subject_specific_titles(tmp_path):
    path = tmp_path / "handbook.docx"
    document = Document()
    for heading, body in (
        ("Unit 1", None),
        ("Cell structure", None),
        ("1. Introduction", "Overview"),
        ("1.1 Components", "Details"),
        ("2. Methods", "Procedures"),
        ("Unit 2", None),
        ("Genetics", None),
        ("1. Introduction", "New unit"),
    ):
        document.add_heading(heading, level=1)
        if body:
            document.add_paragraph(body)
    document.save(path)
    assert [page.section for page in extract_document(path)] == [
        "Unit 1: Cell structure > 1. Introduction",
        "Unit 1: Cell structure > 1. Introduction > 1.1 Components",
        "Unit 1: Cell structure > 2. Methods",
        "Unit 2: Genetics > 1. Introduction",
    ]


def test_docx_custom_outline_style_is_a_heading(tmp_path):
    path = tmp_path / "custom.docx"
    document = Document()
    style = document.styles.add_style("CourseSection", WD_STYLE_TYPE.PARAGRAPH)
    outline = OxmlElement("w:outlineLvl")
    outline.set(qn("w:val"), "0")
    style.element.get_or_add_pPr().append(outline)
    document.add_paragraph("Course overview", style="CourseSection")
    document.add_paragraph("Learning outcomes")
    document.save(path)
    assert extract_document(path)[0].section == "Course overview"


def test_corpus_persists_navigable_document_section_leaf_tree(tmp_path):
    path = tmp_path / "course.docx"
    document = Document()
    document.add_heading("Chương A", level=1)
    document.add_paragraph("Nội dung chương A.")
    document.add_heading("Khái niệm", level=2)
    document.add_paragraph("Giải thích khái niệm A.")
    document.add_heading("Chương B", level=1)
    document.add_heading("Khái niệm", level=2)
    document.add_paragraph("Giải thích khái niệm B.")
    document.save(path)
    settings = load_settings(tmp_path)
    db = Database(settings.db_path)
    db.initialize()

    corpus = build_corpus([path], {str(path): {"course": "Môn học", "source_type": "docx"}}, settings, {"chunk_tokens": 20, "overlap_tokens": 3})
    nodes = {row["node_id"]: row for row in map(json.loads, corpus.hierarchy_path.read_text().splitlines())}
    chunks = [Chunk(**json.loads(line)) for line in corpus.chunks_path.read_text().splitlines()]
    root = next(node for node in nodes.values() if node["kind"] == "document")
    chapters = [nodes[child] for child in root["children"]]
    assert [node["title"] for node in chapters] == ["Chương A", "Chương B"]
    first_subsection = next(nodes[child] for child in chapters[0]["children"] if child in nodes)
    second_subsection = next(nodes[child] for child in chapters[1]["children"] if child in nodes)
    assert first_subsection["title"] == second_subsection["title"] == "Khái niệm"
    assert first_subsection["node_id"] != second_subsection["node_id"]
    assert all(chunk.parent_id in nodes and chunk.chunk_id in nodes[chunk.parent_id]["children"] for chunk in chunks)
    assert next(chunk for chunk in chunks if "Giải thích khái niệm B" in chunk.text).parent_id == second_subsection["node_id"]


def test_pdf_without_outline_does_not_invent_section_from_first_line(tmp_path):
    path = tmp_path / "book.pdf"
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "This is a running header")
    page.insert_text((72, 100), "Body paragraph")
    document.save(path)
    document.close()
    assert extract_document(path)[0].section == ""
    chunks, _ = build_hierarchy(extract_document(path), doc_id="d", course="M", source_type="textbook", chunk_tokens=50, overlap_tokens=5)
    assert chunks[0].section == ""


def test_landscape_pdf_slide_uses_prominent_title_without_bookmarks(tmp_path):
    path = tmp_path / "slides.pdf"
    document = pymupdf.open()
    page = document.new_page(width=720, height=540)
    page.insert_text((70, 60), "Cell structure", fontsize=32)
    page.insert_text((70, 180), "A cell has a membrane", fontsize=18)
    page.insert_text((70, 220), "and genetic material", fontsize=18)
    page.insert_text((680, 520), "1", fontsize=10)
    document.save(path)
    document.close()
    assert extract_document(path)[0].section == "Cell structure"


def test_ocr_quality_gate_rejects_diagram_noise():
    assert usable_ocr("Bài học về xử lý ảnh. Phát hiện biên giúp nhận biết ranh giới của các đối tượng trong ảnh.")
    assert not usable_ocr("⁄⁄ ey ¬ VA / Z ⁄ ⁄/ ‚/ LZ ⁄ \\ 7 + WIM p47 /,j ¢)")


def test_retrieval_fusion_and_grounded_answer(monkeypatch):
    chunks = {
        "c1": Chunk("c1", "d1", "AI101", "slide", 1, "Mã môn", "Mã môn AI101"),
        "c2": Chunk("c2", "d1", "AI101", "slide", 2, "Khái niệm", "Giải thích học máy"),
    }
    assert minmax_scores({"c1": 5.0, "c2": 5.0}) == {"c1": 1.0, "c2": 1.0}

    exact_alpha, exact_signals = adaptive_alpha(
        "Mã môn AI101 là gì?", alpha0=0.5, beta=0.3, idf={"ai101": 1.0, "rare": 5.0}
    )
    semantic_alpha, _ = adaptive_alpha(
        "Giải thích học máy", alpha0=0.5, beta=0.3, idf={"học": 0.1, "máy": 0.1, "rare": 5.0}
    )
    assert exact_signals["code"] == 1.0
    assert exact_alpha > semantic_alpha

    fused = fuse_weighted(
        bm25_scores={"c1": 8.0, "c2": 1.0},
        dense_scores={"c1": 0.6, "c2": 0.5},
        chunks=chunks,
        alpha=0.7,
    )
    assert fused[0].chunk.chunk_id == "c1"

    monkeypatch.setattr("src.rag.retrieve", lambda query, index, config: fused)

    class FakeCompletions:
        def __init__(self):
            self.calls = 0

        def invoke(self, messages, **kwargs):
            self.calls += 1
            return SimpleNamespace(
                text="Theo tài liệu [1] và [99].",
                usage_metadata={"input_tokens": 10, "output_tokens": 5},
            )

    completions = FakeCompletions()
    client = completions
    answer = answer_question(
        "Mã môn AI101 là gì?",
        index=SimpleNamespace(expand_chunk=lambda chunk, _budget: chunk),
        rag_config=RagConfig(method="weighted", use_reranker=False),
        client=client,
        model="test-model",
    )
    assert "[1]" in answer.text and "[99]" not in answer.text
    assert answer.citations[0]["chunk_id"] == "c1"
    assert answer.citations[0]["source_type"] == "slide"

    refused = answer_question(
        "Câu hỏi ngoài tài liệu",
        index=SimpleNamespace(expand_chunk=lambda chunk, _budget: chunk),
        rag_config=RagConfig(method="weighted", refusal_threshold=2.0, use_reranker=False),
        client=client,
        model="test-model",
    )
    assert refused.refused is True
    assert completions.calls == 1


def test_single_retrievers_do_not_run_the_other_model():
    chunk = Chunk("c1", "d1", "CSDL", "slide", 1, "", "Cơ sở dữ liệu")

    class Index:
        chunks = {"c1": chunk}

        def sparse_scores(self, query, limit):
            assert query == "Cơ sở dữ liệu" and limit == 10
            return {"c1": 1.0}

        def dense_scores(self, query, limit):
            assert query == "Cơ sở dữ liệu" and limit == 10
            return {"c1": 0.9}

    index = Index()
    index.dense_scores = lambda *args: (_ for _ in ()).throw(AssertionError("dense called"))
    assert retrieve("Cơ sở dữ liệu", index, RagConfig(method="bm25", top_l=10))[0].chunk.chunk_id == "c1"
    index.dense_scores = lambda *args: {"c1": 0.9}
    index.sparse_scores = lambda *args: (_ for _ in ()).throw(AssertionError("bm25 called"))
    assert retrieve("Cơ sở dữ liệu", index, RagConfig(method="dense", top_l=10))[0].chunk.chunk_id == "c1"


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


def test_rag_deduplicates_adjacent_pages_already_covered_by_expansion(monkeypatch):
    chunks, nodes = build_hierarchy(
        [PageText(1, "Chương 1", "Nội dung trang một."), PageText(2, "Chương 1", "Nội dung trang hai."), PageText(3, "Chương 2", "Nội dung chương hai.")],
        doc_id="d1", course="M", source_type="slide", chunk_tokens=50, overlap_tokens=0,
    )
    monkeypatch.setattr("src.index.embed_documents", lambda texts, _m: [[1.0, 0.0] for _ in texts])
    monkeypatch.setenv("EMBEDDING_API_KEY", "test-key")
    from qdrant_client import QdrantClient
    import tempfile
    from src.index import RetrievalIndex

    with tempfile.TemporaryDirectory() as tmp:
        index = RetrievalIndex.build(chunks, Path(tmp) / "idx", "whitespace", "api-model", qdrant_client=QdrantClient(":memory:"), hierarchy_nodes=nodes)
        monkeypatch.setattr("src.rag.retrieve", lambda *_args: [SearchResult(c, 1.0 - i * 0.1, i + 1, "dense") for i, c in enumerate(chunks)])
        captured = []
        client = SimpleNamespace(invoke=lambda msgs, **_kw: captured.append(msgs[1]["content"]) or SimpleNamespace(text="Trả lời [1] [2].", usage_metadata={"input_tokens": 5, "output_tokens": 3}))
        answer = answer_question("Hỏi", index, RagConfig(context_k=2, context_parent_words=200, use_reranker=False), client, "test")
        assert [c["chunk_id"] for c in answer.citations] == [chunks[0].chunk_id, chunks[2].chunk_id]
        assert captured[0].count("Nội dung trang hai.") == 1


def test_rag_keeps_non_overlapping_docx_chunks_in_same_section(monkeypatch):
    from qdrant_client import QdrantClient
    import tempfile
    from src.index import RetrievalIndex

    chunks, nodes = build_hierarchy(
        [
            PageText(1, "Mục 1", "a1 a2 a3 a4 a5 a6 a7 a8"),
            PageText(2, "Mục 1", "b1 b2 b3 b4 b5 b6 b7 b8"),
            PageText(3, "Mục 1", "c1 c2 c3 c4 c5 c6 c7 c8"),
        ],
        doc_id="d1", course="M", source_type="docx", file_type="docx", chunk_tokens=8, overlap_tokens=0,
    )
    assert len(chunks) == 3
    assert len({c.parent_id for c in chunks}) == 1
    monkeypatch.setattr("src.index.embed_documents", lambda texts, _m: [[1.0, 0.0] for _ in texts])
    monkeypatch.setenv("EMBEDDING_API_KEY", "test-key")
    with tempfile.TemporaryDirectory() as tmp:
        index = RetrievalIndex.build(chunks, Path(tmp) / "idx", "whitespace", "api-model", qdrant_client=QdrantClient(":memory:"), hierarchy_nodes=nodes)
        monkeypatch.setattr("src.rag.retrieve", lambda *_args: [
            SearchResult(chunks[0], 0.9, 1, "dense"),
            SearchResult(chunks[2], 0.8, 2, "dense"),
        ])
        client = SimpleNamespace(invoke=lambda msgs, **_kw: SimpleNamespace(text="Trả lời [1] [2].", usage_metadata={"input_tokens": 4, "output_tokens": 2}))
        answer = answer_question("Hỏi", index, RagConfig(context_k=2, context_parent_words=10, use_reranker=False), client, "test")
        assert [c["chunk_id"] for c in answer.citations] == [chunks[0].chunk_id, chunks[2].chunk_id]


def test_grouped_citations_keep_valid_numbers_and_strip_invalid():
    from src.rag import _valid_citations

    r1 = SearchResult(Chunk("c1", "d1", "M", "slide", 1, "", "A"), 0.9, 1, "rrf")
    r2 = SearchResult(Chunk("c2", "d1", "M", "slide", 2, "", "B"), 0.8, 2, "rrf")
    cleaned, cited = _valid_citations("Ý một [1, 2], ý hai [1; 99], ý ba [99, 100].", [r1, r2])
    assert "[1, 2]" in cleaned and "[1]" in cleaned and "99" not in cleaned and "100" not in cleaned
    assert [c["number"] for c in cited] == [1, 2]

    cleaned_semi, cited_semi = _valid_citations("So sánh [1; 2].", [r1, r2])
    assert cleaned_semi == "So sánh [1, 2]."
    assert [c["number"] for c in cited_semi] == [1, 2]

    cleaned_bad, cited_bad = _valid_citations("Ngoài tài liệu [99, 100].", [r1, r2])
    assert cleaned_bad == "Ngoài tài liệu."
    assert cited_bad == []


def test_rag_keeps_uncovered_third_page_without_repeating_middle_page(monkeypatch):
    from qdrant_client import QdrantClient
    import tempfile
    from src.index import RetrievalIndex

    chunks, nodes = build_hierarchy(
        [
            PageText(1, "Chương 1", "Nội dung trang một."),
            PageText(2, "Chương 1", "Nội dung trang hai."),
            PageText(3, "Chương 1", "Nội dung trang ba."),
        ],
        doc_id="d1", course="M", source_type="slide", chunk_tokens=50, overlap_tokens=0,
    )
    monkeypatch.setattr("src.index.embed_documents", lambda texts, _m: [[1.0, 0.0] for _ in texts])
    monkeypatch.setenv("EMBEDDING_API_KEY", "test-key")
    with tempfile.TemporaryDirectory() as tmp:
        index = RetrievalIndex.build(
            chunks, Path(tmp) / "idx", "whitespace", "api-model",
            qdrant_client=QdrantClient(":memory:"), hierarchy_nodes=nodes,
        )
        monkeypatch.setattr("src.rag.retrieve", lambda *_args: [
            SearchResult(chunks[0], 0.95, 1, "dense"),
            SearchResult(chunks[2], 0.85, 2, "dense"),
        ])
        captured = []
        client = SimpleNamespace(
            invoke=lambda msgs, **_kw: captured.append(msgs[1]["content"])
            or SimpleNamespace(text="Trả lời [1] [2].", usage_metadata={"input_tokens": None, "output_tokens": None})
        )
        answer = answer_question(
            "Hỏi", index, RagConfig(context_k=2, context_parent_words=200, use_reranker=False), client, "test",
        )
        assert [c["chunk_id"] for c in answer.citations] == [chunks[0].chunk_id, chunks[2].chunk_id]
        assert "Nội dung trang ba." in captured[0]
        assert captured[0].count("Nội dung trang hai.") == 1
        assert answer.prompt_tokens == 0 and answer.completion_tokens == 0


def test_docx_nfd_bold_numbered_heading_recognized(tmp_path):
    import unicodedata

    path = tmp_path / "nfd.docx"
    document = Document()
    bold_heading = document.add_paragraph()
    bold_heading.add_run(unicodedata.normalize("NFD", "Chương 1")).bold = True
    document.add_paragraph("Nội dung chương một.")
    document.save(path)

    pages = extract_document(path)
    assert len(pages) == 1
    assert pages[0].section == unicodedata.normalize("NFC", "Chương 1")
    assert pages[0].text == "Nội dung chương một."


def test_portrait_pdf_infers_structural_headings_without_bookmarks(tmp_path):
    path = tmp_path / "portrait_lecture.pdf"
    document = pymupdf.open()
    page1 = document.new_page(width=595, height=842)
    page1.insert_text((72, 120), "I. Overview of perception", fontsize=16)
    page1.insert_text((72, 160), "Perception reflects objective reality in practice.", fontsize=11)
    page2 = document.new_page(width=595, height=842)
    page2.insert_text((72, 120), "Continuation of the same section.", fontsize=11)
    document.save(path)
    document.close()

    pages = extract_document(path)
    assert pages[0].section == "I. Overview of perception"
    assert pages[1].section == "I. Overview of perception"


def test_build_hierarchy_includes_course_and_title_context_header():
    pages = [PageText(1, "", "Phạm trù thực tiễn là cơ sở của nhận thức.")]
    chunks, nodes = build_hierarchy(
        pages,
        doc_id="d1",
        course="Triết học Mác - Lênin",
        source_type="textbook",
        chunk_tokens=100,
        overlap_tokens=10,
        title="bai_giang_triet.pdf",
        file_type="pdf",
    )
    assert chunks[0].section == ""
    assert chunks[0].text.startswith("Triết học Mác - Lênin | bai_giang_triet.pdf\n")
    validate_hierarchy(chunks, nodes)


def test_ocr_config_falls_back_to_llm_env_and_accepts_dedicated_env(monkeypatch):
    from src.documents import ocr_config

    for key in ("OCR_API_KEY", "OCR_BASE_URL", "OCR_MODEL", "LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL", "OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("LLM_API_KEY", "llm-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://llm.example/v1/chat/completions")
    monkeypatch.setenv("LLM_MODEL", "vision-fallback")
    assert ocr_config() == {
        "api_key": "llm-key",
        "base_url": "https://llm.example/v1",
        "model": "vision-fallback",
    }

    monkeypatch.setenv("OCR_API_KEY", "ocr-key")
    monkeypatch.setenv("OCR_BASE_URL", "https://ocr.example/v1/")
    monkeypatch.setenv("OCR_MODEL", "ocr-vision-model")
    assert ocr_config() == {
        "api_key": "ocr-key",
        "base_url": "https://ocr.example/v1",
        "model": "ocr-vision-model",
    }


def test_pdf_uses_ocr_api_with_retry_when_page_has_no_text_layer(tmp_path, monkeypatch):
    import io
    import unicodedata
    from urllib.error import URLError

    path = tmp_path / "scanned.pdf"
    doc = pymupdf.open()
    doc.new_page(width=400, height=500)
    doc.save(path)
    doc.close()

    monkeypatch.setenv("OCR_API_KEY", "ocr-secret")
    monkeypatch.setenv("OCR_BASE_URL", "https://ocr.example/v1")
    monkeypatch.setenv("OCR_MODEL", "vision-ocr")
    monkeypatch.setattr("src.documents.time.sleep", lambda _s: None)
    attempts = []

    def fake_urlopen(request, timeout):
        payload = json.loads(request.data)
        attempts.append((request.full_url, request.get_header("Authorization"), payload["model"]))
        assert payload["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
        assert timeout == 60
        if len(attempts) == 1:
            raise URLError("transient")
        nfd_text = unicodedata.normalize("NFD", "Cân bằng lược đồ xám là phương pháp tăng cường độ tương phản ảnh.")
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": nfd_text}}]}).encode("utf-8"))

    monkeypatch.setattr("src.documents.urlopen", fake_urlopen)
    pages = extract_document(path)
    assert len(attempts) == 2
    assert attempts[0] == ("https://ocr.example/v1/chat/completions", "Bearer ocr-secret", "vision-ocr")
    assert pages[0].text == unicodedata.normalize("NFC", "Cân bằng lược đồ xám là phương pháp tăng cường độ tương phản ảnh.")
    assert pages[0].warning == ""


def test_pdf_ocr_api_missing_config_sets_warning_without_crashing(tmp_path, monkeypatch):
    path = tmp_path / "blank.pdf"
    doc = pymupdf.open()
    doc.new_page()
    doc.save(path)
    doc.close()

    for key in ("OCR_API_KEY", "OCR_MODEL", "LLM_API_KEY", "LLM_MODEL", "OPENAI_API_KEY", "OPENAI_MODEL"):
        monkeypatch.delenv(key, raising=False)
    pages = extract_document(path)
    assert pages[0].text == ""
    assert "OCR API" in pages[0].warning
