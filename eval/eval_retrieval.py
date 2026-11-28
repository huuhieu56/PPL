"""Tier 1 Academic Retrieval Evaluation: IR metrics, ablation matrix, and refusal threshold sweep."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.chunking import tokenize_vi
from src.documents import PageText
from src.models import RagConfig, SearchResult


def _ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    if not tokens:
        return set()
    width = min(n, len(tokens))
    return {tuple(tokens[i : i + width]) for i in range(len(tokens) - width + 1)}


def match_reference_pages(
    reference_contexts: list[str],
    pages_by_doc: dict[str, list[PageText]],
) -> tuple[str, list[int]]:
    """Recover the source (doc_id, sorted_pages) for Ragas reference contexts.

    Uses NFC-normalized Vietnamese tokenization and greedy trigram set cover per
    context so both single-page and cross-page contexts resolve accurately while
    avoiding spurious matches on unrelated pages.
    """
    tokenized_contexts = [tokenize_vi(ctx) for ctx in reference_contexts if ctx and ctx.strip()]
    tokenized_contexts = [tokens for tokens in tokenized_contexts if tokens]
    if not tokenized_contexts or not pages_by_doc:
        return "", []

    best_doc_id = ""
    best_pages: list[int] = []
    best_covered_total = 0

    for doc_id, pages in pages_by_doc.items():
        if not pages:
            continue
        page_tokens = [(page.page, tokenize_vi(page.text)) for page in pages]
        doc_matched_pages: set[int] = set()
        doc_covered_total = 0

        for ctx_tokens in tokenized_contexts:
            n = min(3, len(ctx_tokens))
            ctx_grams = _ngrams(ctx_tokens, n)
            if not ctx_grams:
                continue
            page_grams = [(page_num, _ngrams(tokens, n)) for page_num, tokens in page_tokens]
            remaining = set(ctx_grams)
            min_gain = 1 if len(ctx_grams) < 10 else max(2, int(0.05 * len(ctx_grams)))
            picked_for_ctx: list[int] = []

            while remaining:
                best_page_num = None
                best_gain = 0
                best_total = 0
                for page_num, grams in page_grams:
                    if page_num in picked_for_ctx:
                        continue
                    gain = len(remaining & grams)
                    if gain <= 0:
                        continue
                    total = len(ctx_grams & grams)
                    if (
                        gain > best_gain
                        or (gain == best_gain and total > best_total)
                        or (gain == best_gain and total == best_total and (best_page_num is None or page_num < best_page_num))
                    ):
                        best_page_num = page_num
                        best_gain = gain
                        best_total = total

                if best_page_num is None or best_gain == 0:
                    break
                if picked_for_ctx and best_gain < min_gain:
                    break
                picked_for_ctx.append(best_page_num)
                doc_matched_pages.add(best_page_num)
                doc_covered_total += best_gain
                matched_grams = next(grams for pnum, grams in page_grams if pnum == best_page_num)
                remaining -= matched_grams

        if doc_covered_total > best_covered_total:
            best_covered_total = doc_covered_total
            best_doc_id = doc_id
            best_pages = sorted(doc_matched_pages)

    if best_covered_total == 0:
        return "", []
    return best_doc_id, best_pages


def _chunk_page_keys(result: SearchResult) -> set[tuple[str, int]]:
    start = result.chunk.page
    end = result.chunk.page_end if result.chunk.page_end is not None and result.chunk.page_end >= start else start
    return {(result.chunk.doc_id, page) for page in range(start, end + 1)}


def score_retrieval_sample(
    results: list[SearchResult],
    expected_doc_id: str,
    expected_pages: list[int],
    ks: tuple[int, ...] = (1, 3, 5, 10),
) -> dict[str, float]:
    """Compute Hit@k, Recall@k, MRR@max_k, and nDCG@max_k with deduplicated (doc_id, page) hits."""
    max_k = max(ks)
    relevant = {(expected_doc_id, int(p)) for p in expected_pages} if expected_doc_id else set()
    metrics: dict[str, float] = {}

    if not relevant:
        for k in ks:
            metrics[f"hit@{k}"] = 0.0
            metrics[f"recall@{k}"] = 0.0
        metrics[f"mrr@{max_k}"] = 0.0
        metrics[f"ndcg@{max_k}"] = 0.0
        return metrics

    seen_relevant: set[tuple[str, int]] = set()
    first_hit_rank: int | None = None
    dcg = 0.0
    covered_by_rank: dict[int, set[tuple[str, int]]] = {}

    for rank, result in enumerate(results[:max_k], start=1):
        new_hits = (_chunk_page_keys(result) & relevant) - seen_relevant
        if new_hits:
            if first_hit_rank is None:
                first_hit_rank = rank
            seen_relevant.update(new_hits)
            dcg += 1.0 / math.log2(rank + 1)
        covered_by_rank[rank] = set(seen_relevant)

    final_covered = set(seen_relevant)
    for k in ks:
        covered_k = covered_by_rank.get(min(k, len(results[:max_k])), final_covered) if results[:max_k] else set()
        metrics[f"hit@{k}"] = 1.0 if covered_k else 0.0
        metrics[f"recall@{k}"] = len(covered_k) / len(relevant)

    metrics[f"mrr@{max_k}"] = (1.0 / first_hit_rank) if first_hit_rank is not None else 0.0
    ideal_hits = min(len(relevant), max_k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    metrics[f"ndcg@{max_k}"] = (dcg / idcg) if idcg > 0 else 0.0
    return metrics


def sweep_refusal_thresholds(
    answerable_scores: list[float],
    unanswerable_scores: list[float],
    thresholds: list[float],
) -> list[dict]:
    """Evaluate refusal detection metrics across candidate thresholds (refuse when score < threshold)."""
    rows: list[dict] = []
    total = len(answerable_scores) + len(unanswerable_scores)
    for threshold in thresholds:
        t = float(threshold)
        tp = sum(1 for score in unanswerable_scores if score < t)
        fn = len(unanswerable_scores) - tp
        fp = sum(1 for score in answerable_scores if score < t)
        tn = len(answerable_scores) - fp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        false_refusal_rate = fp / len(answerable_scores) if answerable_scores else 0.0
        refusal_accuracy = (tp + tn) / total if total > 0 else 0.0
        rows.append(
            {
                "threshold": t,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "false_refusal_rate": false_refusal_rate,
                "refusal_accuracy": refusal_accuracy,
            }
        )
    return rows


def _format_markdown_report(ablation_rows: list[dict], sweep_rows: list[dict], best_threshold: dict | None, sweep_label: str) -> str:
    lines = [
        "# Tier 1 Retrieval Ablation & Refusal Threshold Sweep",
        "",
        "## Retrieval Ablation",
        "",
        "| Method | Rerank | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Avg Latency (ms) |",
        "| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in ablation_rows:
        m = row["metrics"]
        lines.append(
            f"| `{row['method']}` | {'yes' if row['use_reranker'] else 'no'} "
            f"| {m['hit@1']:.4f} | {m['hit@3']:.4f} | {m['hit@5']:.4f} | {m['hit@10']:.4f} "
            f"| {m['recall@1']:.4f} | {m['recall@3']:.4f} | {m['recall@5']:.4f} | {m['recall@10']:.4f} "
            f"| {m['mrr@10']:.4f} | {m['ndcg@10']:.4f} | {row['avg_latency_ms']:.1f} |"
        )

    lines.extend(["", f"## Refusal Threshold Sweep (`{sweep_label}`)", ""])
    if best_threshold is not None:
        lines.append(
            f"Best threshold: **`{best_threshold['threshold']:.4f}`** "
            f"(F1={best_threshold['f1']:.4f}, Precision={best_threshold['precision']:.4f}, "
            f"Recall={best_threshold['recall']:.4f}, False Refusal Rate={best_threshold['false_refusal_rate']:.4f})"
        )
        lines.append("")
    lines.extend(
        [
            "| Threshold | TP | FP | FN | TN | Precision | Recall | F1 | False Refusal Rate | Accuracy |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in sweep_rows:
        lines.append(
            f"| {row['threshold']:.4f} | {row['tp']} | {row['fp']} | {row['fn']} | {row['tn']} "
            f"| {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} "
            f"| {row['false_refusal_rate']:.4f} | {row['refusal_accuracy']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from dotenv import load_dotenv
    from qdrant_client import QdrantClient
    from src.config import load_yaml
    from src.index import RetrievalIndex
    from src.reranking import rerank
    from src.retrieval import retrieve

    load_dotenv(root / ".env", override=False)

    parser = argparse.ArgumentParser(description="Tier 1 retrieval ablation and refusal threshold sweep.")
    parser.add_argument("--dataset", type=Path, default=root / "eval/dataset_eval.jsonl")
    parser.add_argument("--index-dir", type=Path, default=root / "eval/index")
    parser.add_argument("--qdrant-dir", type=Path, default=root / "eval/qdrant")
    parser.add_argument("--output-dir", type=Path, default=root / "eval/results")
    parser.add_argument("--no-rerank", action="store_true", help="Skip reranker configurations.")
    args = parser.parse_args(argv)

    samples = [
        json.loads(line)
        for line in args.dataset.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    answerable = [
        sample for sample in samples
        if sample.get("answerable", True) and sample.get("expected_doc_id") and sample.get("expected_pages")
    ]
    unanswerable = [sample for sample in samples if not sample.get("answerable", True)]

    yaml_cfg = load_yaml(root / "configs/default.yaml").get("retrieval", {})
    base_cfg = RagConfig(**{k: v for k, v in yaml_cfg.items() if k in RagConfig.__dataclass_fields__})

    methods = ("bm25", "dense", "rrf", "weighted", "adaptive")
    rerank_flags = (False,) if args.no_rerank else (False, True)
    sweep_use_reranker = not args.no_rerank
    sweep_label = "rrf + reranker" if sweep_use_reranker else "rrf (no reranker)"

    ablation_rows: list[dict] = []
    sweep_answerable_scores: list[float] = []
    sweep_unanswerable_scores: list[float] = []

    import src.index as index_module

    client = QdrantClient(path=str(args.qdrant_dir))
    original_embed_query = index_module.embed_query
    query_vec_cache: dict[tuple[str, str], list[float]] = {}

    def cached_embed_query(text: str, model: str):
        key = (text, model)
        if key not in query_vec_cache:
            query_vec_cache[key] = original_embed_query(text, model)
        return query_vec_cache[key]

    index_module.embed_query = cached_embed_query
    try:
        index = RetrievalIndex.load(args.index_dir, qdrant_client=client)
        for method in methods:
            for use_reranker in rerank_flags:
                cfg = replace(base_cfg, method=method, use_reranker=use_reranker)
                per_sample_scores: list[dict[str, float]] = []
                latencies_ms: list[float] = []

                for sample in answerable:
                    started = time.perf_counter()
                    results = retrieve(sample["user_input"], index, cfg)
                    if use_reranker:
                        results, _ = rerank(sample["user_input"], results, cfg.rerank_n)
                    elapsed_ms = (time.perf_counter() - started) * 1000.0
                    latencies_ms.append(elapsed_ms)
                    per_sample_scores.append(
                        score_retrieval_sample(results, sample["expected_doc_id"], sample["expected_pages"])
                    )
                    if method == "rrf" and use_reranker == sweep_use_reranker:
                        sweep_answerable_scores.append(results[0].score if results else float("-inf"))

                if method == "rrf" and use_reranker == sweep_use_reranker:
                    for sample in unanswerable:
                        results = retrieve(sample["user_input"], index, cfg)
                        if use_reranker:
                            results, _ = rerank(sample["user_input"], results, cfg.rerank_n)
                        sweep_unanswerable_scores.append(results[0].score if results else float("-inf"))

                metric_keys = list(per_sample_scores[0].keys()) if per_sample_scores else [
                    "hit@1", "hit@3", "hit@5", "hit@10",
                    "recall@1", "recall@3", "recall@5", "recall@10",
                    "mrr@10", "ndcg@10",
                ]
                mean_metrics = {
                    key: (sum(s[key] for s in per_sample_scores) / len(per_sample_scores)) if per_sample_scores else 0.0
                    for key in metric_keys
                }
                avg_latency = (sum(latencies_ms) / len(latencies_ms)) if latencies_ms else 0.0
                row = {
                    "method": method,
                    "use_reranker": use_reranker,
                    "samples": len(answerable),
                    "metrics": mean_metrics,
                    "avg_latency_ms": avg_latency,
                }
                ablation_rows.append(row)
                print(
                    f"[Tier 1] {method:8s} rerank={str(use_reranker):5s} "
                    f"Hit@5={mean_metrics['hit@5']:.4f} MRR@10={mean_metrics['mrr@10']:.4f} "
                    f"nDCG@10={mean_metrics['ndcg@10']:.4f} ({avg_latency:.1f} ms)",
                    flush=True,
                )
    finally:
        index_module.embed_query = original_embed_query
        client.close()

    coarse_thresholds = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    coarse_sweep = sweep_refusal_thresholds(sweep_answerable_scores, sweep_unanswerable_scores, coarse_thresholds)
    best_coarse = max(coarse_sweep, key=lambda r: (r["f1"], -r["false_refusal_rate"])) if coarse_sweep else None
    all_thresholds = set(coarse_thresholds)
    if best_coarse is not None:
        center = best_coarse["threshold"]
        for delta in (-0.075, -0.05, -0.025, 0.025, 0.05, 0.075):
            candidate = round(center + delta, 4)
            if candidate >= 0.0:
                all_thresholds.add(candidate)
    sweep_rows = sweep_refusal_thresholds(
        sweep_answerable_scores,
        sweep_unanswerable_scores,
        sorted(all_thresholds),
    )
    best_threshold = max(sweep_rows, key=lambda r: (r["f1"], -r["false_refusal_rate"])) if sweep_rows else None

    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": str(args.dataset),
        "answerable_samples": len(answerable),
        "unanswerable_samples": len(unanswerable),
        "ablation": ablation_rows,
        "refusal_sweep": {
            "config": sweep_label,
            "best": best_threshold,
            "rows": sweep_rows,
        },
    }
    json_path = args.output_dir / "retrieval_ablation.json"
    md_path = args.output_dir / "retrieval_ablation.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(_format_markdown_report(ablation_rows, sweep_rows, best_threshold, sweep_label), encoding="utf-8")
    print(f"Saved Tier 1 results to {json_path} and {md_path}", flush=True)


if __name__ == "__main__":
    main()
