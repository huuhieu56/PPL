"""Fresh source extraction/indexing with system code; native Ragas generation + ground-truth page mapping."""
import hashlib
import json
import os
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['RAGAS_DO_NOT_TRACK'] = 'true'
# Ragas invokes asyncio.run between stages; keep its HTTP client on one loop.
import nest_asyncio
nest_asyncio.apply()
from dotenv import load_dotenv
load_dotenv(ROOT / '.env', override=False)

from langchain_core.documents import Document
from qdrant_client import QdrantClient
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.run_config import RunConfig
from ragas.testset import TestsetGenerator
from ragas.testset.synthesizers.single_hop.specific import SingleHopSpecificQuerySynthesizer

from eval.eval_retrieval import match_reference_pages
from src.chunking import build_hierarchy
from src.config import load_settings, load_yaml
from src.documents import extract_document
from src.embeddings import api_embeddings, embedding_config
from src.index import RetrievalIndex
from src.rag import chat_model

PRESERVE_FILES = {'unanswerable_seed.jsonl', 'report'}

folder = ROOT / 'eval'
source_folder = ROOT / 'data'
source_paths = [source_folder / relative for relative in (
    'triet_hoc/triet_hoc_mac_lenin_2021.pdf',
    'kinh_te_chinh_tri/kinh_te_chinh_tri_mac_lenin.pdf',
    'cnxh_khoa_hoc/chu_nghia_xa_hoi_khoa_hoc_2021.pdf',
    'lich_su_dang/lich_su_dang_2023.pdf',
    'tu_tuong_hcm/tu_tuong_ho_chi_minh_2021.pdf',
)]
missing = [str(path) for path in source_paths if not path.is_file()]
if missing:
    raise SystemExit('Thiếu PDF nguồn: ' + ', '.join(missing) + '. Chưa xóa kết quả cũ.')
if not source_paths:
    raise SystemExit(f'Không tìm thấy PDF nguồn tại {source_folder}. Chưa xóa kết quả cũ.')

# Every generation invocation starts from scratch; preserve scripts, docs, and unanswerable seed.
for path in folder.iterdir():
    if path.suffix not in {'.py', '.md'} and path.name not in PRESERVE_FILES:
        shutil.rmtree(path) if path.is_dir() else path.unlink()
(folder / 'results').mkdir()

settings = load_settings(ROOT)
yaml_cfg = load_yaml(ROOT / 'configs/default.yaml')
chunking_cfg = yaml_cfg.get('chunking', {})
chunk_words = int(chunking_cfg.get('chunk_words', 450))
overlap_words = int(chunking_cfg.get('overlap_words', 75))

rng = random.Random(20261005)
chunks, nodes, documents, source_records = [], [], [], []
pages_by_doc = {}
excerpt_pages_by_doc = {}
source_by_doc = {}

for path in source_paths:
    course = path.parent.name
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    doc_id = digest[:24]
    pages = extract_document(path)
    assert any(p.text.strip() for p in pages), f'No extracted text: {path.name}'
    pages_by_doc[doc_id] = pages
    source_by_doc[doc_id] = path.name
    new_chunks, new_nodes = build_hierarchy(
        pages,
        doc_id=doc_id,
        course=course,
        source_type='textbook',
        chunk_tokens=chunk_words,
        overlap_tokens=overlap_words,
        title=path.name,
        file_type='pdf',
    )
    chunks.extend(new_chunks)
    nodes.extend(new_nodes)
    # Sample 4 spread-out 4-page excerpts per textbook (16 pages/book, 80 pages total) for 100 diverse questions.
    eligible = [i for i in range(5, max(6, len(pages) - 4)) if all(len(p.text.split()) >= 100 for p in pages[i:i + 4])]
    if not eligible:
        eligible = list(range(0, max(1, len(pages) - 4), 4))
    chosen_starts: list[int] = []
    if len(eligible) <= 4:
        chosen_starts = eligible
    else:
        step = len(eligible) / 4
        for slot in range(4):
            bucket = eligible[int(slot * step): max(int((slot + 1) * step), int(slot * step) + 1)]
            pick = rng.choice(bucket)
            if not chosen_starts or all(abs(pick - prev) >= 4 for prev in chosen_starts):
                chosen_starts.append(pick)
            else:
                for cand in bucket:
                    if all(abs(cand - prev) >= 4 for prev in chosen_starts):
                        chosen_starts.append(cand)
                        break
    book_excerpt_pages = []
    for start in sorted(chosen_starts):
        excerpt = pages[start:start + 4]
        book_excerpt_pages.extend(excerpt)
        documents.append(
            Document(
                page_content='\n\n'.join(p.text for p in excerpt),
                metadata={'doc_id': doc_id, 'source': path.name, 'pages': [p.page for p in excerpt]},
            )
        )
    excerpt_pages_by_doc[doc_id] = book_excerpt_pages
    source_records.append({
        'doc_id': doc_id,
        'course': course,
        'source': str(path),
        'filename': path.name,
        'sha256': digest,
        'extracted_pages': len(pages),
        'chunks': len(new_chunks),
        'benchmark_source_pages': [p.page for p in book_excerpt_pages],
    })
    print('Fresh extraction/chunking:', course, len(pages), len(new_chunks), 'sampled pages:', len(book_excerpt_pages), flush=True)

(folder / 'sources.json').write_text(json.dumps(source_records, ensure_ascii=False, indent=2), encoding='utf-8')

embedding = embedding_config(os.environ['EMBEDDING_MODEL'])
client = QdrantClient(path=str(folder / 'qdrant'))
try:
    RetrievalIndex.build(
        chunks,
        folder / 'index',
        'whitespace',
        embedding['model'],
        qdrant_client=client,
        hierarchy_nodes=nodes,
    )
finally:
    client.close()
print('Fresh system index built:', len(chunks), flush=True)

embeddings = LangchainEmbeddingsWrapper(
    api_embeddings(embedding['model'], embedding['base_url'], os.environ['EMBEDDING_API_KEY'])
)
model = chat_model(settings)
model.max_retries = 2
run_config = RunConfig(timeout=120, max_retries=2, max_workers=2)
llm = LangchainLLMWrapper(model, run_config=run_config, bypass_n=True)
generator = TestsetGenerator(llm=llm, embedding_model=embeddings)

try:
    testset = generator.generate_with_langchain_docs(
        documents,
        testset_size=100,
        query_distribution=[(SingleHopSpecificQuerySynthesizer(llm=llm), 1.0)],
        run_config=run_config,
    )
    raw_rows = testset.to_evaluation_dataset().to_list()

    dataset_rows = []
    for row in raw_rows:
        ref_contexts = row.get('reference_contexts') or []
        doc_id, matched_pages = match_reference_pages(ref_contexts, pages_by_doc)
        if not doc_id or not matched_pages:
            # Fallback to excerpt pages only when exact page overlap is zero.
            doc_id, matched_pages = match_reference_pages(
                [row.get('user_input', ''), row.get('reference', '')],
                excerpt_pages_by_doc,
            )
            if doc_id and not matched_pages:
                matched_pages = [p.page for p in excerpt_pages_by_doc[doc_id]]
        dataset_rows.append({
            'user_input': row.get('user_input', ''),
            'reference': row.get('reference', ''),
            'reference_contexts': ref_contexts,
            'expected_doc_id': doc_id,
            'expected_source': source_by_doc.get(doc_id, ''),
            'expected_pages': matched_pages,
            'answerable': True,
        })

    seed_path = folder / 'unanswerable_seed.jsonl'
    if seed_path.is_file():
        for line in seed_path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                dataset_rows.append(json.loads(line))

    (folder / 'dataset_eval.jsonl').write_text(
        ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in dataset_rows),
        encoding='utf-8',
    )
    print(
        'Generated eval/dataset_eval.jsonl:',
        len(raw_rows), 'answerable +',
        len(dataset_rows) - len(raw_rows), 'unanswerable =',
        len(dataset_rows), 'total',
        flush=True,
    )
except Exception as error:
    (folder / 'results/generation_error.json').write_text(
        json.dumps({'error_type': type(error).__name__, 'message': str(error)[:300]}),
        encoding='utf-8',
    )
    raise
