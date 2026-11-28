# Thiết kế nâng cấp kiến trúc RAG, xử lý tiếng Việt, tối ưu tài nguyên và đánh giá 2 tầng

- **Ngày**: 2026-11-28
- **Nhánh**: `feat/rag-improvements`
- **Phạm vi**: Dự án (multi-module refactoring + 2-tier academic evaluation)

---

## 1. Mục tiêu & Lý do (Intent & Why)

Hệ thống hiện tại đã có khung RAG phân cấp (`document -> section -> page -> leaf`) và versioning corpus nguyên tử, nhưng đang tồn tại nợ kỹ thuật (technical debt), lãng phí tài nguyên/chi phí API, và nhiều lỗi ảnh hưởng trực tiếp đến độ chính xác truy xuất & trả lời tiếng Việt. Đồng thời, bộ đánh giá (`eval/`) mới chỉ dừng ở 25 câu *single-hop* chấm bằng Ragas, chưa đủ chuẩn học thuật để chứng minh hiệu quả từng thành phần RAG.

Đợt nâng cấp này nhằm:
1. Chuyển hệ thống sang **thuần API** (LLM, Embedding, Rerank), dọn bỏ code local encoder dư thừa.
2. Loại bỏ các nút thắt gây **tốn tài nguyên & chi phí** (re-embed toàn bộ corpus, không dọn version cũ, rebuild BM25 mỗi rerun Streamlit, thiếu Qdrant payload index, SQLite dễ lock).
3. Chuẩn hóa **xử lý tiếng Việt thuần Python** và sửa các lỗi lõi của pipeline RAG (dấu câu BM25, trùng lặp ngữ cảnh khi mở rộng trang kế cận, citation gộp `[1, 2]`, follow-up rewrite làm mất yêu cầu định dạng, ngưỡng từ chối `refusal_threshold` lệch thang điểm).
4. Xây dựng **bộ đánh giá 2 tầng** chuẩn học thuật: tầng IR + Refusal tái lập 100% (không tốn LLM judge) kết hợp tầng Generation bằng Ragas.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Thuần API, cấu hình tường minh**: Tách riêng cấu hình `LLM_*`, `EMBEDDING_*`, `RERANK_*`; không còn nhánh `sentence_transformers` local.
- **Xử lý tiếng Việt sạch, không thêm thư viện NLP ngoài**: Chuẩn hóa Unicode NFC, tách dấu câu chuẩn Unicode, đồng bộ tokenizer giữa BM25 và `adaptive_alpha`, tách nhãn vị trí (`[Trang N]` / `[Đoạn N]`) khỏi text lập chỉ mục.
- **Không lãng phí tài nguyên khi vận hành**: Tái sử dụng vector cũ theo `chunk_id` khi thêm/xóa tài liệu; tự dọn version cũ sau khi publish; cache `scoped()` BM25; bật Qdrant payload index `doc_id`; bật SQLite `WAL` + `busy_timeout`.
- **Sửa các lỗi lõi RAG**: Chống trùng lặp trang kế cận trong `expand_chunk`; hỗ trợ citation gộp (`[1, 2]`, `[1; 2]`); giữ yêu cầu câu gốc sau follow-up rewrite và hạch toán đủ token; ngưỡng từ chối nhất quán theo thang điểm.
- **Eval 2 tầng**: Đo `Recall@k`, `MRR`, `nDCG@k`, bảng ablation (`bm25`, `dense`, `rrf`, `adaptive` ± `reranker`), `refusal accuracy` trên tập unanswerable, cùng 4 metric Ragas + citation validity + latency/token.

### Non-Goals
- Không thay đổi giao diện từ Streamlit sang framework khác (vẫn giữ Streamlit phục vụ mục đích học thuật).
- Không tách kiến trúc thành FastAPI backend riêng.
- Không thêm thư viện tách từ tiếng Việt ngoài (`pyvi`, `underthesea`).
- Không xây dựng hệ thống quản lý nhiều tài khoản / OAuth / thanh toán.

### Anti-Goals (Thất bại dù code chạy được)
- Mất tính **atomic rollback** khi thêm/xóa tài liệu lỗi giữa chừng (corpus đang chạy bị hỏng hoặc lệch giữa SQLite, Qdrant và `chunks.jsonl`).
- Vẫn phải gọi Embedding API lại cho toàn bộ corpus cũ khi chỉ thêm hoặc xóa 1 tài liệu.
- False refusal xảy ra chỉ vì LLM gộp citation kiểu `[1, 2]`.
- Test suite hiện có bị giảm độ phủ hoặc mất khả năng chạy offline (không gọi mạng thật khi chạy `pytest`).

---

## 3. Ràng buộc (Constraints)

- Python 3.11+, giữ nguyên stack lõi: `streamlit`, `pymupdf`, `python-docx`, `python-pptx`, `rank-bm25`, `qdrant-client`, `langchain-openai`, `pyyaml`, `sqlite3`.
- Mọi unit/regression test phải chạy hoàn toàn offline (mock HTTP/API và dùng `QdrantClient(":memory:")`).
- Dữ liệu hiện có trong `data/` và định dạng SQLite table hiện tại tương thích ngược (không phá vỡ schema `app.db` hiện có).

---

## 4. Các phương án đã cân nhắc (Approaches)

1. **Phương án A — Nâng cấp có kiểm soát trên kiến trúc Versioned Corpus hiện tại (Đã chọn)**
   - Giữ kiến trúc module sạch và cơ chế `version_id` + staging + atomic publish; tái sử dụng vector cũ từ collection Qdrant trước đó khi tạo version mới, và dọn rác version cũ sau khi publish thành công.
   - *Lý do chọn*: Giải quyết triệt để chi phí re-embed, rác lưu trữ và toàn bộ lỗi RAG/tiếng Việt trong khi vẫn bảo toàn atomic rollback và tính tái lập theo `version_id` cho thực nghiệm học thuật.
2. **Phương án B — Single Live Qdrant Collection (cập nhật tại chỗ theo `doc_id`)**
   - *Đánh đổi*: Không cần copy vector giữa các collection, nhưng mất atomic rollback (lỗi giữa chừng làm lệch SQLite/Qdrant/chunks) và mất khả năng cố định `corpus_version` cho lịch sử chat và benchmark.
3. **Phương án C — Tách FastAPI Backend + Streamlit Frontend mỏng**
   - *Đánh đổi*: Tách biệt tốt hơn với rerun của Streamlit và chịu tải đồng thời cao hơn, nhưng tăng gấp đôi độ phức tạp vận hành, vượt quá nhu cầu học thuật hiện tại.

---

## 5. Thiết kế chi tiết

> Các quyết định do người dùng chốt trực tiếp được đánh dấu **[User decided]**; các quyết định kỹ thuật đề xuất để tránh mơ hồ được đánh dấu **[Engineering call]**.

### 5.1. Thuần API & Dọn nợ kỹ thuật cấu hình

- **[User decided]** Bỏ hoàn toàn nhánh `EMBEDDING_PROVIDER=local` (`sentence_transformers`, `load_encoder`, `DEFAULT_BGE_M3_REVISION`, batch size CUDA) trong `src/embeddings.py`, `src/index.py`, `src/corpus.py` và các test liên quan.
- **[User decided]** Tách 3 nhóm biến môi trường rõ ràng trong `.env.example` và `src/config.py`:
  - **LLM**: `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` (giữ fallback `OPENAI_*` để tương thích ngược **[Engineering call]**).
  - **Embedding**: `EMBEDDING_API_KEY`, `EMBEDDING_BASE_URL`, `EMBEDDING_MODEL`.
  - **Rerank**: `RERANK_API_KEY` (fallback về `EMBEDDING_API_KEY` nếu không set để không phá cấu hình cũ **[Engineering call]**), `RERANK_BASE_URL` (mặc định `https://openrouter.ai/api/v1/rerank`), `RERANK_MODEL` (mặc định `voyageai/rerank-2.5-lite`).
- **[Engineering call]** `src/reranking.py` bổ sung retry với exponential backoff nhẹ (tối đa 2 lần retry cho lỗi mạng / HTTP 429 / 5xx), timeout rõ ràng (30s).
- **[Engineering call]** Gom cấu hình chunking vào `configs/default.yaml`:
  ```yaml
  chunking:
    chunk_words: 450
    overlap_words: 75
  ```
  Đổi tên trường rõ bản chất đếm *từ* (`chunk_words`, `overlap_words`) — vẫn chấp nhận key cũ `chunk_tokens`/`overlap_tokens` khi đọc manifest cũ để tương thích ngược. `pages/2_Documents.py` đọc từ `configs/default.yaml` thay vì hard-code.

### 5.2. Xử lý tiếng Việt thuần Python, Parse & Chunking (`hierarchical-v11`)

- **[User decided]** Xử lý tiếng Việt thuần Python (không dùng `pyvi`/`underthesea`):
  - Chuẩn hóa Unicode **NFC** (`unicodedata.normalize("NFC", text)`) ngay tại `src/documents.py` trên toàn bộ text trích xuất từ PDF (cả native và OCR), DOCX, PPTX, và chuẩn hóa NFC cho cả query đầu vào trong `tokenize_vi`.
  - `tokenize_vi(text)` trong `src/chunking.py`: chuẩn hóa NFC → lower → `re.findall(r"[^\W_]+(?:[-/][^\W_]+)*", text, flags=re.UNICODE)` để **tách dấu câu** khỏi từ nhưng vẫn giữ nguyên các mã kỹ thuật/mã môn/số hiệu (vd `AI101`, `CS-101`, `2024/2025`, `SKD1103`).
  - `adaptive_alpha` trong `src/retrieval.py` dùng đúng `tokenize_vi(query)` để tra `index.bm25.idf`, đảm bảo 100% khớp key.
- **[Engineering call]** Tách nhãn vị trí khỏi text đem đi lập chỉ mục:
  - Trong `build_hierarchy` (`chunking = "hierarchical-v11"`): không chèn tiền tố `[Trang N]` / `[Đoạn N]` vào `chunk.text` hay `node["text"]` (tránh làm nhiễu BM25 và vector embedding). Thông tin trang/đoạn đã được lưu đầy đủ trong `chunk.page`, `chunk.page_end`, `chunk.file_type` và được `_prompt()` format rõ ràng trong header `[n] Tài liệu: ...; trang/slide: X–Y; mục: ...`.
  - Nâng `chunking` version lên `"hierarchical-v11"` trong `src/corpus.py` để cache cũ (`v8/v9/v10`) tự động rebuild sạch sang định dạng mới.

### 5.3. Tái sử dụng Vector, Dọn rác, Qdrant Payload Index & BM25 Cache

- **[Engineering call]** **Tái sử dụng vector cũ khi rebuild corpus** (`src/index.py` & `src/corpus.py`):
  - `RetrievalIndex.build(...)` nhận thêm tham số tùy chọn `reuse_collection: str | None = None`.
  - Khi `reuse_collection` tồn tại trên Qdrant và có cùng `embedding_config` (model + base_url), hệ thống `retrieve` các vector đã có theo tập `point_id` (`uuid5(NAMESPACE_URL, chunk.chunk_id)`), chỉ gọi `embed_documents` cho những `chunk_id` chưa có vector, rồi upsert toàn bộ sang collection mới.
  - Đảm bảo thêm 1 tài liệu hoặc xóa 1 tài liệu chỉ tốn chi phí embed cho đúng các chunk mới (0 API call khi xóa tài liệu!).
- **[Engineering call]** **Tự dọn version cũ sau khi publish**:
  - Sau khi `database.publish_corpus(...)` thành công trong `index_corpus`, giữ lại phiên bản `active` (và tùy chọn `keep_previous=0` mặc định, hoặc cấu hình số bản giữ lại) rồi xóa các Qdrant collection cũ, thư mục `data/processed/<old>`, `data/indexes/<old>` không còn dùng và các file staged không thuộc bất kỳ document active nào.
- **[Engineering call]** **Qdrant payload index**:
  - Ngay sau `client.create_collection(...)`, gọi `client.create_payload_index(collection, field_name="doc_id", field_schema=models.PayloadSchemaType.KEYWORD)` để filter theo `doc_id` không phải full-scan.
- **[Engineering call]** **Cache `index.scoped(doc_ids)`**:
  - Cache kết quả `BM25L` theo `tuple(sorted(doc_ids))` bên trong `RetrievalIndex` (ví dụ dict `_scoped_cache` giới hạn kích thước nhỏ, LRU 8 entry) để các lượt rerun của Streamlit không phải tokenize & dựng lại BM25 liên tục.

### 5.4. Retrieval, Expansion Deduplication, Citation, Follow-up & Refusal

- **[Engineering call]** **Chống trùng lặp trang kế cận trong `expand_chunk` & `answer_question`**:
  - `expand_chunk` trả về thêm (hoặc gắn trên metadata/object kết quả mở rộng) tập `covered_node_ids: frozenset[str]` gồm `parent_id` gốc và mọi `page["node_id"]` kế cận đã được gộp vào `body`, đồng thời vẫn giữ nguyên hành vi span `(word_start, word_end)` cho các chunk cùng `parent_id`.
  - Trong `answer_question` (`src/rag.py`), khi duyệt danh sách `results` để chọn `context_k` ngữ cảnh: bỏ qua candidate nếu (a) trùng `parent_id` với độ chồng lấn từ ≥ 50% như hiện tại, **hoặc** (b) `chunk.parent_id` đã nằm trong `covered_node_ids` của một ngữ cảnh đã chọn (hoặc có giao `covered_node_ids` đáng kể với ngữ cảnh đã chọn).
- **[Engineering call]** **Citation parser hỗ trợ gộp nguồn (`src/rag.py`)**:
  - `_valid_citations` nhận cả dạng đơn `[1]` lẫn dạng gộp `[1, 2]`, `[1; 2]`, `[1, 3, 5]`: tách các số hợp lệ, lọc số ngoài phạm vi, và giữ lại chuỗi sạch (vd `[1, 99]` → `[1]`; `[1, 2]` giữ nguyên `[1, 2]` và ghi nhận cả 2 nguồn vào `citations`).
- **[Engineering call]** **Follow-up rewrite giữ ý định gốc & hạch toán đủ token (`src/rag.py`)**:
  - Dùng `search_query` cho bước `retrieve` + `rerank`.
  - Khi tạo prompt sinh câu trả lời (`_prompt`), truyền câu hỏi gốc `query` cùng ngữ cảnh làm rõ nếu `search_query != query` (ví dụ: *"Câu hỏi gốc: {query}\nTruy vấn đã làm rõ theo hội thoại: {search_query}"*) để không mất yêu cầu định dạng (như bảng so sánh, gạch đầu dòng, tóm tắt ngắn).
  - Cộng dồn `input_tokens` / `output_tokens` của bước `rewrite_followup` vào `RagAnswer.prompt_tokens` / `completion_tokens`.
- **[Engineering call]** **Chuẩn hóa `refusal_threshold`**:
  - Trong `src/rag.py` và `pages/3_RAG_Settings.py`, làm rõ thang điểm áp dụng:
    - Nếu `use_reranker=True`: so sánh trên reranker relevance score (`[0, 1]`).
    - Nếu `use_reranker=False` và `method == "dense"`: so sánh trên cosine similarity (`[-1, 1]`).
    - Nếu `use_reranker=False` và `method in {"rrf", "bm25", "weighted", "adaptive"}`: vẫn cho phép threshold nhưng hiển thị rõ thang điểm tương ứng trên UI (`RRF: 0–0.033`, `weighted/adaptive: 0–1`, `reranker: 0–1`) và kiểm chứng ngưỡng tối ưu qua Eval Tầng 1.

### 5.5. Độ tin cậy SQLite (`src/storage.py`)

- **[Engineering call]** Trong `Database._connect()`:
  - Đặt `sqlite3.connect(self.path, timeout=10.0)`.
  - Bật `PRAGMA journal_mode=WAL;` và `PRAGMA busy_timeout=5000;` (bỏ qua nếu database là `:memory:`).

### 5.6. Bộ đánh giá 2 tầng chuẩn học thuật (`eval/`)

- **[User decided]** Xây dựng hệ thống eval gồm 2 tầng rõ ràng **và chạy trực tiếp trên API thật từ `.env`** ở cuối đợt triển khai để sinh bộ benchmark, bảng ablation, và hiệu chỉnh giá trị `refusal_threshold` tối ưu vào `configs/default.yaml`:
  1. **Tầng 1 — Retrieval & Refusal Eval (`eval/eval_retrieval.py`)** *(tái lập 100%, không tốn LLM judge)*:
     - Đọc file benchmark JSONL có schema rõ ràng: `user_input`, `reference` (optional cho tầng 1), `expected_doc_id` / `expected_pages` (chính xác từng trang nguồn), `expected_source`, và cờ `answerable: bool` (gồm cả câu hỏi trong tài liệu và câu hỏi **ngoài tài liệu / unanswerable**).
     - **[Engineering call]** Định nghĩa chính xác độ liên quan (relevance) & công thức IR:
       - Một chunk truy xuất được coi là khớp trang nguồn nếu `chunk.doc_id == expected_doc_id` và khoảng `[chunk.page, chunk.page_end or chunk.page]` giao với `expected_pages`.
       - Tính các chỉ số ở cấp trang đã khử trùng lặp `(doc_id, page)`: **`Hit@k`** (nhị phân: có ít nhất 1 trang khớp trong top-k), **`Recall@k` (k=1, 3, 5, 10)** (tỷ lệ trang trong `expected_pages` được phủ trong top-k), **`MRR@10`** (nghịch đảo thứ hạng của kết quả khớp đầu tiên), và **`nDCG@10`** (độ liên quan nhị phân, tính DCG/IDCG trên số trang duy nhất trong `expected_pages`).
     - Hỗ trợ chế độ **ablation** tự động chạy ma trận cấu hình: `bm25`, `dense`, `rrf`, `weighted`, `adaptive` (mỗi loại có/không `reranker`) và xuất bảng tổng hợp `eval/results/retrieval_ablation.json` + `eval/results/retrieval_ablation.md`.
     - Trên nhóm `answerable=False` kết hợp `answerable=True`, quét các mốc `refusal_threshold` (trên cấu hình mặc định `rrf + reranker`) để báo cáo **Refusal Precision / Recall / F1** và **False Refusal Rate**, từ đó chọn và cập nhật ngưỡng `refusal_threshold` tối ưu vào `configs/default.yaml`.
  2. **Tầng 2 — End-to-End Generation Eval (`eval/run_eval.py`)**:
     - Giữ 4 chỉ số Ragas (`Faithfulness`, `AnswerRelevancy`, `ContextPrecision`, `ContextRecall`) trên nhóm `answerable=True`.
     - Bổ sung chỉ số không cần LLM judge: **Citation Rate / Valid Citation Rate**, **Refusal Accuracy** (đúng từ chối ở `answerable=False`, không từ chối oan ở `answerable=True`), **Latency (p50/p95 retrieval & generation ms)**, và **Token usage**.
  3. **Cập nhật `eval/generate_dataset.py` & `eval/README.md`**:
     - **[Engineering call]** `generate_dataset.py` truy ngược nguồn **chính xác ở cấp trang** (`expected_doc_id`, `expected_source`, `expected_pages`) bằng cách so khớp `reference_contexts` của từng mẫu Ragas với từng trang PDF gốc (thay vì gán cả khối 5 trang làm `expected_pages` gây méo `Recall@1`/`nDCG@10`), gắn `answerable: true`, và ghép thêm tập câu hỏi `unanswerable` (`answerable: false`) để tạo file benchmark hoàn chỉnh.
     - Cập nhật `eval/README.md` hướng dẫn chạy riêng Tầng 1 (nhanh, rẻ) và Tầng 2 (Ragas đầy đủ).
     - Lưu ý: các file lớn/cache sinh ra (`eval/qdrant/`, `eval/index/`) vẫn được `.gitignore`, còn các báo cáo kết quả tổng hợp (`eval/results/retrieval_ablation.md`, `eval/results/summary.json`) được lưu để đối chiếu học thuật.

---

## 6. Phần để lại cho người thực hiện (Left to the Builder)

- Chi tiết đặt tên helper nội bộ và cấu trúc các test case mới (bắt buộc giữ toàn bộ test chạy offline, tăng timeout cho `AppTest` ở `tests/test_ui.py` nếu cần để không bị flaky timeout 3 giây lúc cold start).
- Danh sách bộ câu hỏi seed `unanswerable` mẫu (~10–15 câu tiếng Việt cùng lĩnh vực học tập nhưng không có trong corpus mẫu) để kiểm thử Tầng 1 & Tầng 2.
- Chi tiết thông báo tiếng Việt trên UI Streamlit (`pages/2_Documents.py`, `pages/3_RAG_Settings.py`).
