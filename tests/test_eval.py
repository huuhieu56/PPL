import json
import math
import unicodedata
from pathlib import Path

import pytest

from eval.eval_retrieval import (
    match_reference_pages,
    score_retrieval_sample,
    sweep_refusal_thresholds,
)
from src.documents import PageText
from src.models import Chunk, SearchResult


def _make_result(doc_id: str, page: int, rank: int, page_end: int | None = None, score: float = 1.0) -> SearchResult:
    chunk = Chunk(
        chunk_id=f"{doc_id}-p{page}-r{rank}",
        doc_id=doc_id,
        course="triet_hoc",
        source_type="textbook",
        page=page,
        page_end=page_end,
        section="Chương 1",
        text=f"Nội dung trang {page}",
    )
    return SearchResult(chunk=chunk, score=score, rank=rank, source="rrf")


def test_score_retrieval_sample_computes_hit_recall_mrr_ndcg():
    # Expected: docA pages [10, 11]
    # Rank 1: wrong doc
    # Rank 2: docA page 10 (first hit -> mrr = 1/2, new_hit = {(docA, 10)}, dcg += 1/log2(3))
    # Rank 3: docA page 10 duplicate (must NOT double-count DCG or recall!)
    # Rank 4: docA pages 10..11 multi-page chunk (new_hit = {(docA, 11)}, dcg += 1/log2(5))
    results = [
        _make_result("docB", 10, rank=1),
        _make_result("docA", 10, rank=2),
        _make_result("docA", 10, rank=3),
        _make_result("docA", 10, rank=4, page_end=11),
        _make_result("docC", 1, rank=5),
    ]
    scores = score_retrieval_sample(results, expected_doc_id="docA", expected_pages=[10, 11])

    assert scores["hit@1"] == 0.0
    assert scores["hit@3"] == 1.0
    assert scores["hit@5"] == 1.0
    assert scores["hit@10"] == 1.0

    assert scores["recall@1"] == 0.0
    assert scores["recall@3"] == pytest.approx(0.5)
    assert scores["recall@5"] == pytest.approx(1.0)
    assert scores["recall@10"] == pytest.approx(1.0)

    assert scores["mrr@10"] == pytest.approx(1.0 / 2.0)

    expected_dcg = (1.0 / math.log2(2 + 1)) + (1.0 / math.log2(4 + 1))
    expected_idcg = (1.0 / math.log2(1 + 1)) + (1.0 / math.log2(2 + 1))
    assert scores["ndcg@10"] == pytest.approx(expected_dcg / expected_idcg)

    # Zero-hit case
    miss = score_retrieval_sample([_make_result("docB", 1, rank=1)], "docA", [10, 11])
    assert miss["hit@1"] == 0.0
    assert miss["hit@10"] == 0.0
    assert miss["recall@10"] == 0.0
    assert miss["mrr@10"] == 0.0
    assert miss["ndcg@10"] == 0.0


def test_match_reference_pages_handles_single_and_cross_page_contexts():
    pages_by_doc = {
        "doc_triet": [
            PageText(
                page=10,
                section="Chương 2",
                text=(
                    "Chủ nghĩa duy vật biện chứng khẳng định vật chất có trước ý thức có sau. "
                    "Vận động là phương thức tồn tại của vật chất và không gian thời gian là hình thức tồn tại."
                ),
            ),
            PageText(
                page=11,
                section="Chương 2",
                text=(
                    "Ý thức là sự phản ánh năng động sáng tạo thế giới khách quan vào bộ óc con người. "
                    "Lao động và ngôn ngữ là hai yếu tố quyết định nguồn gốc xã hội của ý thức."
                ),
            ),
            PageText(
                page=12,
                section="Chương 2",
                text="Mối quan hệ biện chứng giữa nguyên nhân và kết quả mang tính khách quan phổ biến.",
            ),
        ],
        "doc_ktct": [
            PageText(
                page=5,
                section="Chương 1",
                text="Hàng hóa có hai thuộc tính cơ bản là giá trị sử dụng và giá trị trao đổi trong kinh tế thị trường.",
            ),
        ],
    }

    # Single-page match (also test NFD input matching NFC page text)
    single_ctx = unicodedata.normalize(
        "NFD",
        "Hàng hóa có hai thuộc tính cơ bản là giá trị sử dụng và giá trị trao đổi",
    )
    doc_id, pages = match_reference_pages([single_ctx], pages_by_doc)
    assert doc_id == "doc_ktct"
    assert pages == [5]

    # Cross-page match spanning end of page 10 and start of page 11
    cross_ctx = (
        "Vận động là phương thức tồn tại của vật chất và không gian thời gian là hình thức tồn tại. "
        "Ý thức là sự phản ánh năng động sáng tạo thế giới khách quan vào bộ óc con người."
    )
    doc_id, pages = match_reference_pages([cross_ctx], pages_by_doc)
    assert doc_id == "doc_triet"
    assert pages == [10, 11]

    # Zero-overlap returns ("", [])
    doc_id, pages = match_reference_pages(
        ["Quantum error correction surface codes require cryogenic dilution refrigerators."],
        pages_by_doc,
    )
    assert doc_id == ""
    assert pages == []


def test_sweep_refusal_thresholds_identifies_best_f1_threshold():
    answerable = [0.7, 0.8, 0.9]
    unanswerable = [0.1, 0.2, 0.3]
    thresholds = [0.0, 0.25, 0.5, 0.75, 1.0]

    rows = sweep_refusal_thresholds(answerable, unanswerable, thresholds)
    assert len(rows) == len(thresholds)

    by_t = {row["threshold"]: row for row in rows}

    # At 0.0: nothing refused -> TP=0, FP=0, FN=3, TN=3
    assert by_t[0.0]["precision"] == 0.0
    assert by_t[0.0]["recall"] == 0.0
    assert by_t[0.0]["f1"] == 0.0
    assert by_t[0.0]["false_refusal_rate"] == 0.0

    # At 0.5: perfect separation -> TP=3, FP=0, FN=0, TN=3
    assert by_t[0.5]["precision"] == pytest.approx(1.0)
    assert by_t[0.5]["recall"] == pytest.approx(1.0)
    assert by_t[0.5]["f1"] == pytest.approx(1.0)
    assert by_t[0.5]["false_refusal_rate"] == pytest.approx(0.0)
    assert by_t[0.5]["refusal_accuracy"] == pytest.approx(1.0)

    # At 0.75: 0.7 falsely refused -> TP=3, FP=1, FN=0, TN=2
    assert by_t[0.75]["precision"] == pytest.approx(3.0 / 4.0)
    assert by_t[0.75]["recall"] == pytest.approx(1.0)
    assert by_t[0.75]["f1"] == pytest.approx(6.0 / 7.0)
    assert by_t[0.75]["false_refusal_rate"] == pytest.approx(1.0 / 3.0)

    best = max(rows, key=lambda row: (row["f1"], -row["false_refusal_rate"]))
    assert best["threshold"] == pytest.approx(0.5)


def test_unanswerable_seed_jsonl_schema():
    seed_path = Path(__file__).resolve().parents[1] / "eval" / "unanswerable_seed.jsonl"
    assert seed_path.is_file()
    lines = [line for line in seed_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 22
    categories = {"out_of_domain": 0, "hard_negative": 0}
    for line in lines:
        row = json.loads(line)
        assert isinstance(row["user_input"], str) and len(row["user_input"].strip()) > 10
        assert row["reference"] == ""
        assert row["reference_contexts"] == []
        assert row["expected_doc_id"] == ""
        assert row["expected_source"] == ""
        assert row["expected_pages"] == []
        assert row["answerable"] is False
        assert row["category"] in categories
        categories[row["category"]] += 1
    assert categories == {"out_of_domain": 12, "hard_negative": 10}
