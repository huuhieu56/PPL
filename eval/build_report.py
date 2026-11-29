"""Build reader-friendly academic evaluation report (Markdown, CSV tables, 300-DPI matplotlib charts) into eval/report/."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

COURSE_LABELS = {
    "triet_hoc": "Triết học Mác - Lênin",
    "kinh_te_chinh_tri": "Kinh tế chính trị Mác - Lênin",
    "cnxh_khoa_hoc": "Chủ nghĩa xã hội khoa học",
    "lich_su_dang": "Lịch sử Đảng Cộng sản Việt Nam",
    "tu_tuong_hcm": "Tư tưởng Hồ Chí Minh",
}

METHOD_LABELS = {
    "bm25": "Từ khóa\n(BM25)",
    "dense": "Ngữ nghĩa\n(Dense)",
    "rrf": "Kết hợp\n(RRF)",
    "weighted": "Kết hợp trọng số\n(Weighted)",
    "adaptive": "Kết hợp thích nghi\n(Adaptive)",
}


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "axes.axisbelow": True,
        "figure.facecolor": "white",
        "axes.facecolor": "#F8FAFC",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": "#0F172A",
    })


def _plot_retrieval_ablation(ablation_rows: list[dict], out_path: Path) -> None:
    _setup_style()
    methods = ["bm25", "dense", "rrf", "weighted", "adaptive"]
    lookup = {(r["method"], bool(r["use_reranker"])): r for r in ablation_rows}

    hit5_no = [lookup.get((m, False), {}).get("metrics", {}).get("hit@5", 0.0) * 100 for m in methods]
    hit5_yes = [lookup.get((m, True), {}).get("metrics", {}).get("hit@5", 0.0) * 100 for m in methods]
    mrr_no = [lookup.get((m, False), {}).get("metrics", {}).get("mrr@10", 0.0) * 100 for m in methods]
    mrr_yes = [lookup.get((m, True), {}).get("metrics", {}).get("mrr@10", 0.0) * 100 for m in methods]

    x = np.arange(len(methods))
    width = 0.36
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), sharey=True)

    for ax, vals_no, vals_yes, title, ylabel in (
        (ax1, hit5_no, hit5_yes, "Tỷ lệ tìm trúng trang giáo trình trong Top 5 (Hit@5)", "Tỷ lệ (%)"),
        (ax2, mrr_no, mrr_yes, "Độ chính xác xếp hạng kết quả đúng (MRR@10)", ""),
    ):
        b1 = ax.bar(x - width / 2, vals_no, width, label="Không dùng Reranker", color="#94A3B8", edgecolor="white")
        b2 = ax.bar(x + width / 2, vals_yes, width, label="Có dùng Reranker (Xếp hạng lại)", color="#2563EB", edgecolor="white")
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=12)
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_LABELS[m] for m in methods], fontsize=9.5)
        ax.set_ylim(0, 108)
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=10.5, fontweight="bold")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.1f}%",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#1E293B",
                )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle("So sánh hiệu quả tìm kiếm giữa các phương pháp (Tầng 1 — Retrieval)", fontsize=13.5, fontweight="bold", y=1.05)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_refusal_sweep(sweep_data: dict, out_path: Path) -> None:
    _setup_style()
    rows = sweep_data.get("rows") or sweep_data.get("sweep") or []
    if not rows:
        return
    thresholds = [r["threshold"] for r in rows]
    f1 = [r["f1"] * 100 for r in rows]
    precision = [r["precision"] * 100 for r in rows]
    recall = [r["recall"] * 100 for r in rows]
    frr = [r["false_refusal_rate"] * 100 for r in rows]
    best = sweep_data.get("best") or {}
    best_th = best.get("threshold")

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    ax.plot(thresholds, f1, marker="o", linewidth=2.4, color="#2563EB", label="Điểm cân bằng F1 (%)")
    ax.plot(thresholds, recall, marker="s", linewidth=1.8, linestyle="--", color="#16A34A", label="Tỷ lệ chặn đúng câu ngoài tài liệu (Recall %)")
    ax.plot(thresholds, precision, marker="^", linewidth=1.6, linestyle=":", color="#7C3AED", label="Độ chuẩn xác khi từ chối (Precision %)")
    ax.plot(thresholds, frr, marker="x", linewidth=2.0, color="#DC2626", label="Tỷ lệ từ chối nhầm câu đúng (False Refusal %)")

    if best_th is not None:
        ax.axvline(best_th, color="#F59E0B", linestyle="-.", linewidth=1.8, label=f"Ngưỡng tối ưu = {best_th:.2f}")
        ax.annotate(
            f"Ngưỡng tối ưu: {best_th:.2f}\nF1 = {best.get('f1', 0)*100:.1f}%",
            xy=(best_th, best.get("f1", 0) * 100),
            xytext=(12, -28),
            textcoords="offset points",
            fontsize=9,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF3C7", edgecolor="#F59E0B"),
            arrowprops=dict(arrowstyle="->", color="#D97706"),
        )

    ax.set_title("Hiệu chỉnh ngưỡng từ chối câu hỏi không có trong giáo trình", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlabel("Ngưỡng điểm tin cậy (refusal_threshold)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Tỷ lệ (%)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(-3, 108)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_ragas_quality(summary: dict, out_path: Path) -> None:
    _setup_style()
    metrics = summary.get("metrics") or {}
    cond = summary.get("conditional_metrics") or {}
    det = summary.get("deterministic") or {}
    by_cat = det.get("unanswerable_by_category") or {}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.3))

    # Panel 1: Ragas 4 metrics (All vs Answered-only)
    keys = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    labels_vi = [
        "Độ trung thực\n(Không bịa)",
        "Độ sát\ncâu hỏi",
        "Độ tinh gọn\nngữ cảnh",
        "Độ bao phủ\nthông tin",
    ]
    all_vals = [(metrics.get(k, {}).get("mean") or 0.0) * 100 for k in keys]
    cond_vals = [(cond.get(k, {}).get("mean") or 0.0) * 100 for k in keys]

    x = np.arange(len(keys))
    w = 0.36
    b1 = ax1.bar(x - w / 2, all_vals, w, label=f"Toàn bộ ({summary.get('answerable_samples', 0)} câu)", color="#64748B", edgecolor="white")
    b2 = ax1.bar(x + w / 2, cond_vals, w, label=f"Câu hệ thống trả lời ({summary.get('answered_answerable_samples', 0)} câu)", color="#0EA5E9", edgecolor="white")
    ax1.set_title("Chất lượng câu trả lời (Đánh giá bằng Ragas)", fontsize=11.5, fontweight="bold", pad=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_vi, fontsize=9.5)
    ax1.set_ylabel("Điểm (%)", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, 112)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 4),
                         textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel 2: Reliability & Safety (Deterministic)
    safe_labels = [
        "Trích dẫn nguồn\nhợp lệ",
        "Chặn câu hỏi\nngoài ngành",
        "Chặn câu bẫy\ncùng môn học",
        "Độ chính xác\nTrả lời / Từ chối",
    ]
    safe_vals = [
        det.get("valid_citation_rate", 0.0) * 100,
        by_cat.get("out_of_domain", {}).get("refusal_rate", det.get("unanswerable_refusal_rate", 0.0)) * 100,
        by_cat.get("hard_negative", {}).get("refusal_rate", det.get("unanswerable_refusal_rate", 0.0)) * 100,
        det.get("refusal_accuracy", 0.0) * 100,
    ]
    colors = ["#16A34A", "#0D9488", "#0284C7", "#2563EB"]
    x2 = np.arange(len(safe_labels))
    bars2 = ax2.bar(x2, safe_vals, width=0.52, color=colors, edgecolor="white")
    ax2.set_title("Độ tin cậy trích dẫn & Khả năng chống bịa thông tin", fontsize=11.5, fontweight="bold", pad=12)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(safe_labels, fontsize=9.5)
    ax2.set_ylim(0, 112)
    for bar in bars2:
        h = bar.get_height()
        ax2.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 4),
                     textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Tổng hợp chất lượng hệ thống RAG (Tầng 2 — End-to-End)", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def build_report(eval_dir: Path | None = None) -> Path:
    base = eval_dir or (ROOT / "eval")
    results_dir = base / "results"
    report_dir = base / "report"
    tables_dir = report_dir / "tables"
    report_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    sources = json.loads((base / "sources.json").read_text(encoding="utf-8")) if (base / "sources.json").is_file() else []
    ablation = json.loads((results_dir / "retrieval_ablation.json").read_text(encoding="utf-8")) if (results_dir / "retrieval_ablation.json").is_file() else {}
    summary = json.loads((results_dir / "summary.json").read_text(encoding="utf-8")) if (results_dir / "summary.json").is_file() else {}

    ablation_rows = ablation.get("ablation") or []
    refusal_sweep = ablation.get("refusal_sweep") or {}

    if ablation_rows:
        _plot_retrieval_ablation(ablation_rows, report_dir / "fig1_retrieval_ablation.png")
        _write_csv(
            tables_dir / "retrieval_ablation.csv",
            ["method", "use_reranker", "hit@1", "hit@3", "hit@5", "hit@10", "recall@5", "mrr@10", "ndcg@10", "avg_latency_ms"],
            [
                {
                    "method": r["method"],
                    "use_reranker": r["use_reranker"],
                    "hit@1": round(r["metrics"]["hit@1"], 4),
                    "hit@3": round(r["metrics"]["hit@3"], 4),
                    "hit@5": round(r["metrics"]["hit@5"], 4),
                    "hit@10": round(r["metrics"]["hit@10"], 4),
                    "recall@5": round(r["metrics"]["recall@5"], 4),
                    "mrr@10": round(r["metrics"]["mrr@10"], 4),
                    "ndcg@10": round(r["metrics"]["ndcg@10"], 4),
                    "avg_latency_ms": round(r["avg_latency_ms"], 1),
                }
                for r in ablation_rows
            ],
        )

    sweep_rows = refusal_sweep.get("rows") or refusal_sweep.get("sweep") or []
    if sweep_rows:
        _plot_refusal_sweep(refusal_sweep, report_dir / "fig2_refusal_sweep.png")
        _write_csv(
            tables_dir / "refusal_sweep.csv",
            ["threshold", "tp", "fp", "fn", "tn", "precision", "recall", "f1", "false_refusal_rate", "accuracy"],
            sweep_rows,
        )

    if summary:
        _plot_ragas_quality(summary, report_dir / "fig3_ragas_quality.png")
        (tables_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if sources:
        (tables_dir / "sources.json").write_text(json.dumps(sources, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Build clean, non-technical-friendly Vietnamese Markdown report
    total_pages = sum(s.get("extracted_pages", 0) for s in sources)
    total_chunks = sum(s.get("chunks", 0) for s in sources)
    det = summary.get("deterministic") or {}
    by_cat = det.get("unanswerable_by_category") or {}
    m_all = summary.get("metrics") or {}
    m_cond = summary.get("conditional_metrics") or {}

    def pct(val: float | None) -> str:
        return "N/A" if val is None else f"{val * 100:.1f}%"

    lines = [
        "# Báo cáo kết quả thực nghiệm đánh giá hệ thống Hỏi đáp tài liệu (RAG)",
        "",
        "## 1. Giải thích nhanh các chỉ số (dành cho người đọc không chuyên kỹ thuật)",
        "",
        "| Chỉ số | Ý nghĩa dễ hiểu | Càng cao hay thấp càng tốt? |",
        "| :--- | :--- | :---: |",
        "| **Hit@5 (Tìm trúng Top 5)** | Trong 100 câu hỏi, có bao nhiêu câu hệ thống tìm ra đúng trang giáo trình chứa đáp án nằm trong 5 kết quả đầu tiên. | **Càng cao càng tốt** |",
        "| **MRR@10 (Thứ hạng đúng)** | Kết quả đúng nằm gần vị trí số 1 đến mức nào (100% nghĩa là luôn nằm ngay vị trí đầu tiên). | **Càng cao càng tốt** |",
        "| **Độ trung thực (Faithfulness)** | Câu trả lời bám sát 100% nội dung tài liệu, không tự bịa thêm kiến thức ngoài. | **Càng cao càng tốt** |",
        "| **Độ sát câu hỏi (Answer Relevancy)** | Câu trả lời có đi thẳng vào trọng tâm câu hỏi của sinh viên hay không. | **Càng cao càng tốt** |",
        "| **Trích dẫn hợp lệ (Valid Citation)** | Mọi câu trả lời đều kèm số nguồn `[1], [2]...` trỏ đúng trang giáo trình có thật. | **Mục tiêu 100%** |",
        "| **Chặn câu ngoài tài liệu / câu bẫy** | Khi sinh viên hỏi kiến thức không có trong 5 giáo trình (kể cả câu bẫy cùng môn học), hệ thống biết từ chối thay vì bịa đáp án. | **Càng cao càng tốt** |",
        "| **Từ chối nhầm (False Refusal)** | Tỷ lệ câu hỏi có đáp án trong giáo trình nhưng hệ thống lại từ chối trả lời. | **Càng thấp càng tốt** |",
        "",
        "---",
        "",
        "## 2. Bộ dữ liệu thực nghiệm (5 giáo trình Lý luận chính trị PTIT)",
        "",
        "| STT | Môn học | File giáo trình | Số trang | Số đoạn (Chunks) |",
        "| :---: | :--- | :--- | ---: | ---: |",
    ]
    for idx, src in enumerate(sources, 1):
        course_name = COURSE_LABELS.get(src.get("course", ""), src.get("course", ""))
        fname = src.get("filename") or Path(src.get("source", "")).name
        lines.append(f"| {idx} | {course_name} | `{fname}` | {src.get('extracted_pages', 0)} | {src.get('chunks', 0)} |")
    lines.append(f"| | **Tổng cộng** | **5 giáo trình** | **{total_pages}** | **{total_chunks}** |")
    lines.extend([
        "",
        f"- **Tổng số câu hỏi kiểm thử**: **{summary.get('samples', 0)} câu**, gồm:",
        f"  - **{summary.get('answerable_samples', 0)} câu có đáp án trong 5 giáo trình** (sinh tự động bằng công cụ chuẩn quốc tế Ragas để đảm bảo khách quan).",
        f"  - **{summary.get('unanswerable_samples', 0)} câu không có đáp án** để kiểm tra khả năng chống bịa: **{by_cat.get('out_of_domain', {}).get('samples', 12)} câu ngoài ngành** + **{by_cat.get('hard_negative', {}).get('samples', 10)} câu bẫy cùng môn học** (hỏi các sự kiện/chính sách mới không có trong giáo trình).",
        "",
        "---",
        "",
        "## 3. Kết quả Tầng 1 — So sánh các phương pháp tìm kiếm (Retrieval Ablation)",
        "",
        "![So sánh phương pháp tìm kiếm](fig1_retrieval_ablation.png)",
        "",
        "| Phương pháp tìm kiếm | Xếp hạng lại (Reranker) | Tìm trúng Top 1 | Tìm trúng Top 5 (Hit@5) | Độ chính xác thứ hạng (MRR@10) | Chất lượng xếp hạng (nDCG@10) | Thời gian TB (ms) |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in ablation_rows:
        m = r["metrics"]
        rr_text = "Có" if r["use_reranker"] else "Không"
        lines.append(
            f"| `{r['method']}` | {rr_text} | {pct(m['hit@1'])} | **{pct(m['hit@5'])}** | {pct(m['mrr@10'])} | {pct(m['ndcg@10'])} | {r['avg_latency_ms']:.0f} |"
        )

    best_sweep = refusal_sweep.get("best") or {}
    lines.extend([
        "",
        "---",
        "",
        "## 4. Hiệu chỉnh ngưỡng từ chối câu hỏi không có trong giáo trình",
        "",
        "![Đường cong hiệu chỉnh ngưỡng từ chối](fig2_refusal_sweep.png)",
        "",
    ])
    if best_sweep:
        lines.append(
            f"- Ngưỡng tối ưu tìm được trên tầng truy xuất: **`refusal_threshold = {best_sweep['threshold']:.2f}`** "
            f"(F1 = **{pct(best_sweep['f1'])}**, Chặn đúng câu ngoài tài liệu = **{pct(best_sweep['recall'])}**, "
            f"Từ chối nhầm ở tầng truy xuất = **{pct(best_sweep['false_refusal_rate'])}**)."
        )

    lines.extend([
        "",
        "---",
        "",
        "## 5. Kết quả Tầng 2 — Chất lượng trả lời cuối cùng (End-to-End)",
        "",
        "![Chất lượng câu trả lời và độ tin cậy](fig3_ragas_quality.png)",
        "",
        "### 5.1. Đánh giá chất lượng câu trả lời (Ragas)",
        "",
        "| Chỉ số chất lượng | Trên toàn bộ câu hỏi có đáp án | Trên các câu hệ thống trả lời |",
        "| :--- | ---: | ---: |",
        f"| **Độ trung thực — không bịa (Faithfulness)** | {pct(m_all.get('faithfulness', {}).get('mean'))} | **{pct(m_cond.get('faithfulness', {}).get('mean'))}** |",
        f"| **Độ sát câu hỏi (Answer Relevancy)** | {pct(m_all.get('answer_relevancy', {}).get('mean'))} | **{pct(m_cond.get('answer_relevancy', {}).get('mean'))}** |",
        f"| **Độ tinh gọn ngữ cảnh (Context Precision)** | {pct(m_all.get('context_precision', {}).get('mean'))} | **{pct(m_cond.get('context_precision', {}).get('mean'))}** |",
        f"| **Độ bao phủ thông tin (Context Recall)** | {pct(m_all.get('context_recall', {}).get('mean'))} | **{pct(m_cond.get('context_recall', {}).get('mean'))}** |",
        "",
        "### 5.2. Độ an toàn, trích dẫn & tốc độ phản hồi",
        "",
        "| Hạng mục | Kết quả đo được |",
        "| :--- | ---: |",
        f"| **Tỷ lệ câu trả lời có trích dẫn nguồn hợp lệ** | **{pct(det.get('valid_citation_rate'))}** |",
        f"| **Chặn đúng câu hỏi ngoài ngành** | **{pct(by_cat.get('out_of_domain', {}).get('refusal_rate'))}** |",
        f"| **Chặn đúng câu hỏi bẫy cùng môn học (Hard Negative)** | **{pct(by_cat.get('hard_negative', {}).get('refusal_rate'))}** |",
        f"| **Độ chính xác quyết định Trả lời / Từ chối (tổng thể)** | **{pct(det.get('refusal_accuracy'))}** |",
        f"| **Tỷ lệ từ chối nhầm (False Refusal Rate)** | **{pct(det.get('false_refusal_rate'))}** |",
        f"| **Thời gian tìm kiếm trung vị (p50) / p95** | {det.get('retrieval_ms_p50', 0):.0f} ms / {det.get('retrieval_ms_p95', 0):.0f} ms |",
        f"| **Thời gian sinh câu trả lời trung vị (p50) / p95** | {det.get('generation_ms_p50', 0):.0f} ms / {det.get('generation_ms_p95', 0):.0f} ms |",
        f"| **Lượng token trung bình mỗi lượt (Input / Output)** | {det.get('avg_prompt_tokens', 0):.0f} / {det.get('avg_completion_tokens', 0):.0f} tokens |",
        "",
        "---",
        "",
        "## 6. Danh sách file xuất ra để đưa vào báo cáo",
        "",
        "- `eval/report/report_summary.md` — Toàn bộ bảng và diễn giải sẵn sàng chép vào báo cáo.",
        "- `eval/report/fig1_retrieval_ablation.png` — Biểu đồ so sánh các phương pháp tìm kiếm (300 DPI).",
        "- `eval/report/fig2_refusal_sweep.png` — Biểu đồ hiệu chỉnh ngưỡng từ chối (300 DPI).",
        "- `eval/report/fig3_ragas_quality.png` — Biểu đồ chất lượng trả lời & độ tin cậy (300 DPI).",
        "- `eval/report/tables/*.csv`, `summary.json`, `sources.json` — Bảng dữ liệu thô để chèn Excel/Word/LaTeX.",
    ])

    report_path = report_dir / "report_summary.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Built report package at {report_dir}", flush=True)
    return report_path


if __name__ == "__main__":
    build_report()
