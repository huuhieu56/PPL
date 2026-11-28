# Trợ lý hỏi đáp tài liệu học tập

Ứng dụng RAG cho PDF, DOCX và PPTX: trích xuất chữ (OCR cho PDF scan), chunk theo cấu trúc, tìm bằng BM25/Qdrant và trả lời có dẫn nguồn. Không diễn giải nội dung hình ảnh.

## Chạy local

```bash
conda create -n ppl-rag python=3.11 -y
conda run -n ppl-rag python -m pip install -r requirements.txt
cp .env.example .env
conda run -n ppl-rag streamlit run app.py
```

Điền cấu hình pure-API trong `.env` (tham khảo `.env.example`):
- **LLM API**: `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` (OpenAI-compatible `/v1`).
- **Embedding API**: `EMBEDDING_API_KEY`, `EMBEDDING_BASE_URL`, `EMBEDDING_MODEL` (OpenAI-compatible `/v1`).
- **Rerank API**: `RERANK_API_KEY` (tùy chọn, fallback về `EMBEDDING_API_KEY`), `RERANK_BASE_URL`, `RERANK_MODEL` (mặc định OpenRouter `voyageai/rerank-2.5-lite`).
- **OCR API (PDF scan)**: `OCR_API_KEY`, `OCR_BASE_URL`, `OCR_MODEL` (tùy chọn, mặc định fallback về cấu hình `LLM_*`; không cần cài Tesseract local).
- **Qdrant**: `QDRANT_URL`, `QDRANT_API_KEY`.
- **Tài khoản seed**: `ADMIN_USERNAME`/`ADMIN_PASSWORD`, `STUDENT_USERNAME`/`STUDENT_PASSWORD`.

Muốn chạy bằng Docker trên máy đã có image `ppl-rag:local`:

```bash
docker build -t ppl-rag:local .
docker compose up -d
```

Docker lưu file upload, SQLite và chỉ mục BM25 trong named volume `app_data`; Qdrant chỉ lưu vector. Không dùng `docker compose down -v` nếu muốn giữ học liệu.

## Sử dụng

1. Đăng nhập admin, mở **Tài liệu**, nhập môn học và tải PDF/DOCX/PPTX. Hệ thống tự lập chỉ mục; nếu lỗi, corpus cũ vẫn hoạt động.
2. Mở **Hỏi đáp**, chọn tài liệu cần tìm hoặc tìm toàn bộ corpus. Kiểm tra câu trả lời bằng đoạn trích dẫn nguồn.
3. Nếu cần, thay phương pháp truy xuất trong **Cấu hình truy xuất**.

DOCX dẫn nguồn theo thứ tự khối nội dung, không dùng số trang giả.

## Đánh giá & Benchmark

Xem hướng dẫn chạy bộ đánh giá 2 tầng (Tier 1 retrieval ablation + refusal threshold sweep, Tier 2 end-to-end Ragas) tại [eval/README.md](eval/README.md).
