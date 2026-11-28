import json
import math
import os
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from src.models import SearchResult

_RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}
_MAX_RETRIES = 2


def rerank_config() -> dict[str, str]:
    api_key = (os.getenv("RERANK_API_KEY") or os.getenv("EMBEDDING_API_KEY") or "").strip()
    if not api_key:
        raise ValueError("RERANK_API_KEY or EMBEDDING_API_KEY is required for reranking")
    base_url = (os.getenv("RERANK_BASE_URL") or "https://openrouter.ai/api/v1/rerank").strip()
    model = (os.getenv("RERANK_MODEL") or "voyageai/rerank-2.5-lite").strip()
    return {"api_key": api_key, "base_url": base_url, "model": model}


def rerank(
    query: str,
    results: list[SearchResult],
    limit: int = 20,
) -> tuple[list[SearchResult], float]:
    if not results:
        return [], 0.0
    if limit < 1:
        raise ValueError("Rerank limit must be positive")
    config = rerank_config()
    started = time.perf_counter()
    candidates = results[:limit]
    request = Request(
        config["base_url"],
        data=json.dumps({
            "model": config["model"],
            "query": query,
            "documents": [result.chunk.text for result in candidates],
            "top_n": len(candidates),
        }).encode(),
        headers={"Authorization": f"Bearer {config['api_key']}", "Content-Type": "application/json"},
        method="POST",
    )
    for attempt in range(_MAX_RETRIES + 1):
        try:
            with urlopen(request, timeout=30) as response:
                items = json.load(response)["results"]
            break
        except HTTPError as exc:
            if exc.code not in _RETRYABLE_HTTP_CODES or attempt == _MAX_RETRIES:
                raise
        except (URLError, TimeoutError):
            if attempt == _MAX_RETRIES:
                raise
        time.sleep(0.5 * (2 ** attempt))
    indices = [item["index"] for item in items]
    if any(type(index) is not int for index in indices) or sorted(indices) != list(range(len(candidates))):
        raise ValueError("Rerank API returned missing, duplicate or invalid document indices")
    if any(not math.isfinite(float(item["relevance_score"])) for item in items):
        raise ValueError("Rerank API returned non-finite scores")
    ordered = sorted(items, key=lambda item: (-float(item["relevance_score"]), candidates[item["index"]].chunk.chunk_id))
    reranked = [
        SearchResult(candidates[item["index"]].chunk, float(item["relevance_score"]), rank, "reranker")
        for rank, item in enumerate(ordered, start=1)
    ]
    return reranked, (time.perf_counter() - started) * 1000
