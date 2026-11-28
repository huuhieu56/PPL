# 2-Tier Academic Evaluation Suite (`eval/`)

Chạy tất cả lệnh từ thư mục gốc PPL. Cần cấu hình `.env` (API keys cho LLM, Embedding, và Reranker) và có 5 file PDF nguồn trong `data/` theo đường dẫn ở `eval/generate_dataset.py`.

## Cài dependency đánh giá

```bash
.venv/bin/python -m pip install -r requirements-eval.txt
```

## Bước 1: Sinh benchmark và index đánh giá

```bash
.venv/bin/python -u eval/generate_dataset.py
```

`eval/generate_dataset.py` thực hiện:
- Đọc cấu hình `chunking` từ `configs/default.yaml`, trích xuất 5 PDF nguồn và xây dựng `eval/index` + `eval/qdrant` bằng pure-API embeddings.
- Dùng Ragas sinh 25 câu hỏi `answerable=true`, tự động ánh xạ chính xác `(expected_doc_id, expected_pages)` bằng `match_reference_pages`.
- Nối thêm 12 câu hỏi ngoài miền kiến thức từ `eval/unanswerable_seed.jsonl` (`answerable=false`) và lưu thành `eval/dataset_eval.jsonl`.
- Xóa các kết quả cũ trong `eval/` nhưng luôn giữ lại script, tài liệu và `eval/unanswerable_seed.jsonl`.

## Tier 1: Đánh giá truy xuất & quét ngưỡng từ chối (`eval/eval_retrieval.py`)

Chạy ma trận ablation trên 5 phương pháp truy xuất (`bm25`, `dense`, `rrf`, `weighted`, `adaptive`) × 2 chế độ reranker (`False`, `True`) và quét ngưỡng `refusal_threshold` trên `rrf + reranker`:

```bash
.venv/bin/python -u eval/eval_retrieval.py
```

Nếu chưa cấu hình reranker hoặc muốn chạy nhanh không có reranker:

```bash
.venv/bin/python -u eval/eval_retrieval.py --no-rerank
```

Kết quả Tier 1:
- `eval/results/retrieval_ablation.json`: đầy đủ `Hit@1/3/5/10`, `Recall@1/3/5/10`, `MRR@10`, `nDCG@10`, `avg_latency_ms` và bảng quét ngưỡng từ chối (Precision, Recall, F1, False Refusal Rate, Accuracy).
- `eval/results/retrieval_ablation.md`: báo cáo Markdown dạng bảng dễ đọc.

## Tier 2: Đánh giá end-to-end RAG + Ragas (`eval/run_eval.py`)

Chạy `src.rag.answer_question` trên toàn bộ `eval/dataset_eval.jsonl`:

```bash
.venv/bin/python -u eval/run_eval.py
```

Tier 2 tính:
- **Ragas (4 metric trên tập `answerable=true`)**: `faithfulness`, `answer_relevancy`, `context_precision`, `context_recall`.
- **Deterministic metrics (trên toàn bộ mẫu)**: `valid_citation_rate`, `refusal_accuracy`, `false_refusal_rate`, `unanswerable_refusal_rate`, `retrieval_ms_p50/p95`, `generation_ms_p50/p95`, `avg_prompt_tokens`, `avg_completion_tokens`.

Kết quả Tier 2:
- `eval/results/responses.jsonl`: câu trả lời, citations và context truy xuất của từng mẫu.
- `eval/results/scores.jsonl`: điểm Ragas từng mẫu (`answerable=true`).
- `eval/results/summary.json`: tổng hợp Ragas + deterministic metrics.

```bash
cat eval/results/summary.json
```

## Kiểm thử unit offline

Các hàm chấm điểm IR, ánh xạ trang tham chiếu, quét ngưỡng từ chối và schema `unanswerable_seed.jsonl` được kiểm thử 100% offline:

```bash
.venv/bin/python -m pytest tests/test_eval.py -v
```
