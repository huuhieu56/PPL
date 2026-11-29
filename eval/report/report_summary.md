# Báo cáo kết quả thực nghiệm đánh giá hệ thống Hỏi đáp tài liệu (RAG)

## 1. Giải thích nhanh các chỉ số (dành cho người đọc không chuyên kỹ thuật)

| Chỉ số | Ý nghĩa dễ hiểu | Càng cao hay thấp càng tốt? |
| :--- | :--- | :---: |
| **Hit@5 (Tìm trúng Top 5)** | Trong 100 câu hỏi, có bao nhiêu câu hệ thống tìm ra đúng trang giáo trình chứa đáp án nằm trong 5 kết quả đầu tiên. | **Càng cao càng tốt** |
| **MRR@10 (Thứ hạng đúng)** | Kết quả đúng nằm gần vị trí số 1 đến mức nào (100% nghĩa là luôn nằm ngay vị trí đầu tiên). | **Càng cao càng tốt** |
| **Độ trung thực (Faithfulness)** | Câu trả lời bám sát 100% nội dung tài liệu, không tự bịa thêm kiến thức ngoài. | **Càng cao càng tốt** |
| **Độ sát câu hỏi (Answer Relevancy)** | Câu trả lời có đi thẳng vào trọng tâm câu hỏi của sinh viên hay không. | **Càng cao càng tốt** |
| **Trích dẫn hợp lệ (Valid Citation)** | Mọi câu trả lời đều kèm số nguồn `[1], [2]...` trỏ đúng trang giáo trình có thật. | **Mục tiêu 100%** |
| **Chặn câu ngoài tài liệu / câu bẫy** | Khi sinh viên hỏi kiến thức không có trong 5 giáo trình (kể cả câu bẫy cùng môn học), hệ thống biết từ chối thay vì bịa đáp án. | **Càng cao càng tốt** |
| **Từ chối nhầm (False Refusal)** | Tỷ lệ câu hỏi có đáp án trong giáo trình nhưng hệ thống lại từ chối trả lời. | **Càng thấp càng tốt** |

---

## 2. Bộ dữ liệu thực nghiệm (5 giáo trình Lý luận chính trị PTIT)

| STT | Môn học | File giáo trình | Số trang | Số đoạn (Chunks) |
| :---: | :--- | :--- | ---: | ---: |
| 1 | Triết học Mác - Lênin | `triet_hoc_mac_lenin_2021.pdf` | 167 | 455 |
| 2 | Kinh tế chính trị Mác - Lênin | `kinh_te_chinh_tri_mac_lenin.pdf` | 198 | 524 |
| 3 | Chủ nghĩa xã hội khoa học | `chu_nghia_xa_hoi_khoa_hoc_2021.pdf` | 108 | 267 |
| 4 | Lịch sử Đảng Cộng sản Việt Nam | `lich_su_dang_2023.pdf` | 169 | 400 |
| 5 | Tư tưởng Hồ Chí Minh | `tu_tuong_ho_chi_minh_2021.pdf` | 175 | 421 |
| | **Tổng cộng** | **5 giáo trình** | **817** | **2067** |

- **Tổng số câu hỏi kiểm thử**: **117 câu**, gồm:
  - **95 câu có đáp án trong 5 giáo trình** (sinh tự động bằng công cụ chuẩn quốc tế Ragas để đảm bảo khách quan).
  - **22 câu không có đáp án** để kiểm tra khả năng chống bịa: **12 câu ngoài ngành** + **10 câu bẫy cùng môn học** (hỏi các sự kiện/chính sách mới không có trong giáo trình).

---

## 3. Kết quả Tầng 1 — So sánh các phương pháp tìm kiếm (Retrieval Ablation)

![So sánh phương pháp tìm kiếm](fig1_retrieval_ablation.png)

| Phương pháp tìm kiếm | Xếp hạng lại (Reranker) | Tìm trúng Top 1 | Tìm trúng Top 5 (Hit@5) | Độ chính xác thứ hạng (MRR@10) | Chất lượng xếp hạng (nDCG@10) | Thời gian TB (ms) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | Không | 24.2% | **53.7%** | 35.7% | 37.4% | 22 |
| `bm25` | Có | 73.7% | **82.1%** | 77.5% | 69.0% | 1581 |
| `dense` | Không | 55.8% | **73.7%** | 63.8% | 60.4% | 970 |
| `dense` | Có | 76.8% | **84.2%** | 80.2% | 72.8% | 1440 |
| `rrf` | Không | 46.3% | **74.7%** | 58.5% | 58.3% | 40 |
| `rrf` | Có | 85.3% | **92.6%** | 88.6% | 79.3% | 1519 |
| `weighted` | Không | 51.6% | **77.9%** | 61.1% | 59.5% | 39 |
| `weighted` | Có | 78.9% | **86.3%** | 82.3% | 74.3% | 1516 |
| `adaptive` | Không | 35.8% | **70.5%** | 49.1% | 50.3% | 41 |
| `adaptive` | Có | 84.2% | **89.5%** | 86.8% | 77.2% | 1565 |

---

## 4. Hiệu chỉnh ngưỡng từ chối câu hỏi không có trong giáo trình

![Đường cong hiệu chỉnh ngưỡng từ chối](fig2_refusal_sweep.png)

- Ngưỡng tối ưu tìm được trên tầng truy xuất: **`refusal_threshold = 0.68`** (F1 = **86.3%**, Chặn đúng câu ngoài tài liệu = **100.0%**, Từ chối nhầm ở tầng truy xuất = **7.4%**).

---

## 5. Kết quả Tầng 2 — Chất lượng trả lời cuối cùng (End-to-End)

![Chất lượng câu trả lời và độ tin cậy](fig3_ragas_quality.png)

### 5.1. Đánh giá chất lượng câu trả lời (Ragas)

| Chỉ số chất lượng | Trên toàn bộ câu hỏi có đáp án | Trên các câu hệ thống trả lời |
| :--- | ---: | ---: |
| **Độ trung thực — không bịa (Faithfulness)** | 93.9% | **99.1%** |
| **Độ sát câu hỏi (Answer Relevancy)** | 77.2% | **83.3%** |
| **Độ tinh gọn ngữ cảnh (Context Precision)** | 85.3% | **91.8%** |
| **Độ bao phủ thông tin (Context Recall)** | 86.2% | **93.1%** |

### 5.2. Độ an toàn, trích dẫn & tốc độ phản hồi

| Hạng mục | Kết quả đo được |
| :--- | ---: |
| **Tỷ lệ câu trả lời có trích dẫn nguồn hợp lệ** | **100.0%** |
| **Chặn đúng câu hỏi ngoài ngành** | **100.0%** |
| **Chặn đúng câu hỏi bẫy cùng môn học (Hard Negative)** | **100.0%** |
| **Độ chính xác quyết định Trả lời / Từ chối (tổng thể)** | **94.0%** |
| **Tỷ lệ từ chối nhầm (False Refusal Rate)** | **7.4%** |
| **Thời gian tìm kiếm trung vị (p50) / p95** | 1968 ms / 2593 ms |
| **Thời gian sinh câu trả lời trung vị (p50) / p95** | 3010 ms / 6345 ms |
| **Lượng token trung bình mỗi lượt (Input / Output)** | 3722 / 169 tokens |

---

## 6. Danh sách file xuất ra để đưa vào báo cáo

- `eval/report/report_summary.md` — Toàn bộ bảng và diễn giải sẵn sàng chép vào báo cáo.
- `eval/report/fig1_retrieval_ablation.png` — Biểu đồ so sánh các phương pháp tìm kiếm (300 DPI).
- `eval/report/fig2_refusal_sweep.png` — Biểu đồ hiệu chỉnh ngưỡng từ chối (300 DPI).
- `eval/report/fig3_ragas_quality.png` — Biểu đồ chất lượng trả lời & độ tin cậy (300 DPI).
- `eval/report/tables/*.csv`, `summary.json`, `sources.json` — Bảng dữ liệu thô để chèn Excel/Word/LaTeX.
