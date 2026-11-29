"""Tier 2 End-to-End Evaluation: run RAG on eval/dataset_eval.jsonl, compute Ragas + deterministic metrics."""
import dataclasses
import json
import math
import os
import re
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

from qdrant_client import QdrantClient
from ragas import EvaluationDataset, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall
from ragas.run_config import RunConfig

from src.config import load_settings, load_yaml
from src.embeddings import api_embeddings, embedding_config
from src.index import RetrievalIndex
from src.models import RagConfig
import src.rag as rag


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    low = math.floor(idx)
    high = math.ceil(idx)
    if low == high:
        return float(ordered[low])
    return float(ordered[low] + (ordered[high] - ordered[low]) * (idx - low))


def _has_valid_citations(answer: dict) -> bool:
    citations = answer.get('citations') or []
    if not citations:
        return False
    cited_numbers = {int(c['number']) for c in citations if 'number' in c and c.get('chunk_id') and c.get('doc_id')}
    if len(cited_numbers) != len(citations):
        return False
    text_markers = [
        int(part)
        for match in re.finditer(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]", answer.get('text', ''))
        for part in re.split(r"\s*[,;]\s*", match.group(1))
    ]
    return bool(text_markers) and all(num in cited_numbers for num in text_markers)


folder = ROOT / 'eval/results'
folder.mkdir(parents=True, exist_ok=True)
dataset_path = ROOT / 'eval/dataset_eval.jsonl'
source = [json.loads(line) for line in dataset_path.read_text(encoding='utf-8').splitlines() if line.strip()]

settings = load_settings(ROOT)
config_values = load_yaml(ROOT / 'configs/default.yaml')['retrieval']
config = RagConfig(**{key: value for key, value in config_values.items() if key in RagConfig.__dataclass_fields__})

client = QdrantClient(path=str(ROOT / 'eval/qdrant'))
index = RetrievalIndex.load(ROOT / 'eval/index', qdrant_client=client)
model = rag.chat_model(settings)

path = folder / 'responses.jsonl'
for old_name in ['responses.jsonl', 'scores.jsonl', 'summary.json']:
    old_path = folder / old_name
    if old_path.exists():
        old_path.unlink()

records = []
trace = []
original_prompt = rag._prompt


def capture_prompt(query, results, *args, **kwargs):
    trace[:] = [result.chunk.text for result in results]
    return original_prompt(query, results, *args, **kwargs)


rag._prompt = capture_prompt
try:
    for i, sample in enumerate(source):
        trace.clear()
        try:
            answer = rag.answer_question(sample['user_input'], index, config, model, settings.llm_model)
            record = {
                'sample': sample,
                'answer': dataclasses.asdict(answer),
                'retrieved_contexts': list(trace),
                'error': None,
            }
        except Exception as error:
            record = {'sample': sample, 'error': type(error).__name__}
        with path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        records.append(record)
        print('RAG', i + 1, '/', len(source), record.get('error') or 'saved', flush=True)
finally:
    rag._prompt = original_prompt
    client.close()

assert not any(record['error'] for record in records), 'Pipeline errors preserved; do not silently exclude samples'
assert not (folder / 'scores.jsonl').exists(), 'Do not overwrite scores'

answerable_records = [r for r in records if r['sample'].get('answerable', True)]
unanswerable_records = [r for r in records if not r['sample'].get('answerable', True)]

ragas_metrics_summary = {}
if answerable_records:
    data = EvaluationDataset.from_list([
        {
            'user_input': record['sample']['user_input'],
            'reference': record['sample'].get('reference', ''),
            'reference_contexts': record['sample'].get('reference_contexts', []),
            'response': record['answer']['text'],
            'retrieved_contexts': record['retrieved_contexts'],
        }
        for record in answerable_records
    ])
    embedding = embedding_config(os.environ['EMBEDDING_MODEL'])
    embeddings = LangchainEmbeddingsWrapper(
        api_embeddings(embedding['model'], embedding['base_url'], os.environ['EMBEDDING_API_KEY'])
    )
    run_config = RunConfig(timeout=120, max_retries=2, max_workers=2)
    metrics = [Faithfulness(), AnswerRelevancy(), ContextPrecision(), ContextRecall()]
    # Request separate generations: an OpenAI-compatible endpoint may ignore n=3.
    result = evaluate(
        data,
        metrics=metrics,
        llm=LangchainLLMWrapper(model, run_config=run_config, bypass_n=True),
        embeddings=embeddings,
        run_config=run_config,
        raise_exceptions=False,
    )
    frame = result.to_pandas()
    frame.to_json(folder / 'scores.jsonl', orient='records', lines=True, force_ascii=False)
    ragas_metrics_summary = {
        metric.name: {
            'mean': None if frame[metric.name].notna().sum() == 0 else float(frame[metric.name].mean()),
            'missing': int(frame[metric.name].isna().sum()),
        }
        for metric in metrics
    }
    answered_mask = [not r['answer']['refused'] for r in answerable_records]
    answered_frame = frame[answered_mask]
    conditional_metrics_summary = {
        metric.name: {
            'mean': None if len(answered_frame) == 0 or answered_frame[metric.name].notna().sum() == 0 else float(answered_frame[metric.name].mean()),
            'missing': int(answered_frame[metric.name].isna().sum()) if len(answered_frame) else 0,
        }
        for metric in metrics
    }
else:
    conditional_metrics_summary = {}

answered_records = [r for r in records if not r['answer']['refused']]
valid_citation_rate = (
    sum(1 for r in answered_records if _has_valid_citations(r['answer'])) / len(answered_records)
    if answered_records else 0.0
)
correct_refusal_decisions = sum(
    1 for r in records if bool(r['answer']['refused']) == (not r['sample'].get('answerable', True))
)
refusal_accuracy = correct_refusal_decisions / len(records) if records else 0.0
false_refusal_rate = (
    sum(1 for r in answerable_records if r['answer']['refused']) / len(answerable_records)
    if answerable_records else 0.0
)
unanswerable_refusal_rate = (
    sum(1 for r in unanswerable_records if r['answer']['refused']) / len(unanswerable_records)
    if unanswerable_records else 0.0
)
unanswerable_by_category = {}
for cat in sorted({r['sample'].get('category', 'unclassified') for r in unanswerable_records}):
    cat_records = [r for r in unanswerable_records if r['sample'].get('category', 'unclassified') == cat]
    unanswerable_by_category[cat] = {
        'samples': len(cat_records),
        'refusal_rate': sum(1 for r in cat_records if r['answer']['refused']) / len(cat_records),
    }

retrieval_latencies = [float(r['answer']['retrieval_ms']) for r in records]
generation_latencies = [float(r['answer']['generation_ms']) for r in records]
prompt_tokens = [int(r['answer']['prompt_tokens']) for r in records]
completion_tokens = [int(r['answer']['completion_tokens']) for r in records]

summary = {
    'samples': len(records),
    'answerable_samples': len(answerable_records),
    'answered_answerable_samples': sum(1 for r in answerable_records if not r['answer']['refused']),
    'unanswerable_samples': len(unanswerable_records),
    'metrics': ragas_metrics_summary,
    'conditional_metrics': conditional_metrics_summary,
    'deterministic': {
        'valid_citation_rate': valid_citation_rate,
        'refusal_accuracy': refusal_accuracy,
        'false_refusal_rate': false_refusal_rate,
        'unanswerable_refusal_rate': unanswerable_refusal_rate,
        'unanswerable_by_category': unanswerable_by_category,
        'retrieval_ms_p50': _percentile(retrieval_latencies, 50),
        'retrieval_ms_p95': _percentile(retrieval_latencies, 95),
        'generation_ms_p50': _percentile(generation_latencies, 50),
        'generation_ms_p95': _percentile(generation_latencies, 95),
        'avg_prompt_tokens': (sum(prompt_tokens) / len(prompt_tokens)) if prompt_tokens else 0.0,
        'avg_completion_tokens': (sum(completion_tokens) / len(completion_tokens)) if completion_tokens else 0.0,
    },
}
(folder / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(json.dumps(summary, ensure_ascii=False), flush=True)
from eval.build_report import build_report
build_report(ROOT / 'eval')
