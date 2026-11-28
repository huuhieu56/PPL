import streamlit as st

from src.config import default_rag_config, load_settings
from src.models import RagConfig
from src.ui import database, require_role


st.set_page_config(page_title="Cấu hình RAG", page_icon="⚙️")
require_role("admin")
settings = load_settings()
db = database()
st.title("Cấu hình RAG")

defaults = default_rag_config(model=settings.llm_model)
methods = ["bm25", "dense", "rrf", "weighted", "adaptive"]
default_method_index = methods.index(defaults.method) if defaults.method in methods else 2

with st.form("rag_config"):
    name = st.text_input("Tên cấu hình", "hybrid-default")
    method = st.selectbox("Phương pháp", methods, index=default_method_index)
    use_reranker = st.checkbox("Dùng reranker", defaults.use_reranker)
    top_l = st.number_input("Top-L mỗi retriever", 10, 500, int(defaults.top_l))
    rerank_n = st.number_input("Candidate rerank", 5, 100, int(defaults.rerank_n))
    context_k = st.number_input("Context chunks", 1, 20, int(defaults.context_k))
    context_parent_words = st.number_input("Ngữ cảnh cha tối đa (từ)", 450, 2000, int(defaults.context_parent_words), 50)
    alpha = st.slider("Alpha BM25", 0.0, 1.0, float(defaults.alpha), 0.05)
    adaptive_beta = st.slider("Beta adaptive (tune trên dev)", -1.0, 1.0, float(defaults.adaptive_beta), 0.05)
    rrf_k = st.number_input("RRF k", 1, 200, int(defaults.rrf_k))
    threshold = st.number_input("Ngưỡng từ chối", value=float(defaults.refusal_threshold), format="%.4f")
    st.caption("Reranker: 0–1 · Dense: -1–1 · RRF: 0–0.033 · Weighted/Adaptive: 0–1")
    model = st.text_input("LLM model", defaults.model or settings.llm_model)
    temperature = st.number_input("Temperature", 0.0, 2.0, float(defaults.temperature), 0.1)
    submitted = st.form_submit_button("Lưu cấu hình", type="primary")
if submitted:
    if rerank_n > top_l or context_k > rerank_n:
        st.error("Cần context_k ≤ rerank_n ≤ top_l.")
    elif not name.strip():
        st.error("Tên cấu hình không được để trống.")
    else:
        db.save_rag_config(
            name.strip(),
            RagConfig(
                method=method,
                top_l=int(top_l),
                rerank_n=int(rerank_n),
                context_k=int(context_k),
                context_parent_words=int(context_parent_words),
                alpha=alpha,
                adaptive_beta=adaptive_beta,
                rrf_k=int(rrf_k),
                refusal_threshold=threshold,
                use_reranker=use_reranker,
                model=model,
                temperature=temperature,
            ),
        )
        st.success("Đã lưu cấu hình.")

configs = db.list_rag_configs()
if configs:
    st.dataframe(configs, width="stretch")
