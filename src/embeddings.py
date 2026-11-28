import os
from functools import lru_cache


def embedding_config(model: str) -> dict[str, str]:
    if not model or not model.strip():
        raise ValueError("EMBEDDING_MODEL is required for API embeddings")
    api_key = (os.getenv("EMBEDDING_API_KEY") or "").strip()
    if not api_key:
        raise ValueError("EMBEDDING_API_KEY is required for API embeddings")
    base_url = (os.getenv("EMBEDDING_BASE_URL") or "https://api.openai.com/v1").strip().rstrip("/")
    if base_url.endswith("/embeddings"):
        base_url = base_url[: -len("/embeddings")].rstrip("/")
    return {"provider": "api", "model": model, "base_url": base_url}


@lru_cache(maxsize=2)
def api_embeddings(model: str, base_url: str, api_key: str):
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=model,
        api_key=api_key,
        base_url=base_url,
        check_embedding_ctx_length=False,
    )


def embed_documents(texts: list[str], model: str) -> list[list[float]]:
    config = embedding_config(model)
    return api_embeddings(model, config["base_url"], os.environ["EMBEDDING_API_KEY"].strip()).embed_documents(texts)


def embed_query(text: str, model: str) -> list[float]:
    config = embedding_config(model)
    return api_embeddings(model, config["base_url"], os.environ["EMBEDDING_API_KEY"].strip()).embed_query(text)
