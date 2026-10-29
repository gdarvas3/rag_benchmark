# RAG Benchmark

A modular, reproducible framework for the **comparative analysis of Retrieval-Augmented Generation
architectures**: dense vector retrieval, hybrid lexical + dense retrieval, knowledge-graph
retrieval (GraphRAG), cross-encoder reranking and an agentic RAG workflow. All variants are
evaluated on the same data, with the same LLM, the same prompt and the same final context budget.

Semester project, Department of Telecommunications and Artificial Intelligence, BME VIK.

## Variants

| Variant | Retrieval | Reranking |
|---|---|---|
| `closed_book` | none (LLM only, baseline) | – |
| `dense`, `dense_rerank` | dense vectors (Qdrant) | –, cross-encoder |
| `hybrid`, `hybrid_rerank` | BM25 + dense, reciprocal rank fusion (Qdrant) | –, cross-encoder |
| `graph`, `graph_rerank` | knowledge graph (LightRAG, hybrid local+global mode) | –, cross-encoder |
| `agentic` | LangGraph agent: query decomposition, tool routing over dense/hybrid/graph, iterative retrieval, sufficiency check | cross-encoder |

**Fair comparison.** `budget_tokens` (default 2000) caps the context the generator finally sees,
in every variant. Graph entity/relation summaries count towards it (at most `kg_max_share` = 50 %).
The agent may search several times but answers from the same budget; its extra work shows up as
cost (LLM calls, tokens, latency). LightRAG indexing and the agent's internal calls use the
generator LLM.

## Datasets

- **HotpotQA** (distractor setting): multi-hop Wikipedia questions. A closed sub-corpus is built
  from the sampled questions' gold and distractor paragraphs; supporting facts give retrieval gold.
- **MultiHop-RAG** (Tang & Yang, 2024): 609 news articles, multi-document questions
  (inference, comparison, temporal, null). `null_query` questions have no gold evidence and are
  excluded from retrieval metrics only.

Sampling is stratified by question type with a fixed seed.

## Metrics

- Retrieval (document level): Recall@k, MRR, nDCG@k (k = 2, 5, 10), plus recall of the packed context.
- Answer: Exact Match, token F1 (official HotpotQA normalisation), answer containment.
- LLM judge (RAGAS): faithfulness, answer relevancy, context precision (reference-based).
- Efficiency: latency per stage (retrieve / rerank / generate / agent overhead), LLM calls,
  prompt and completion tokens, index build time, index size, peak memory.
  `llm_s` sums the original latency of every LLM call even when it was served from the cache, and
  `cached_calls` counts cache hits: stage timings are only comparable for outputs with
  `cached_calls = 0`, so measure latency with a fresh `cache_path`.
  `peak_rss_mb` is process-wide (models loaded by earlier variants stay resident);
  `rss_growth_mb` is what the variant itself added. For clean peaks run one variant per process
  (`--variants`).
- Uncertainty: bootstrap 95 % confidence intervals; paired bootstrap of every variant against
  `closed_book` and of every `*_rerank` variant against its base.

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). Runs on Windows and macOS, no GPU,
Docker or torch needed (embeddings and the cross-encoder run on ONNX via fastembed).

```bash
uv sync
```

### LLM backend

Any OpenAI-compatible endpoint works; everything is configured per experiment in `configs/*.yaml`.

**Local (default): [Ollama](https://ollama.com).** LightRAG's extraction prompts exceed Ollama's
default context window, so start the server with a larger one:

```bash
# Windows (PowerShell): $env:OLLAMA_CONTEXT_LENGTH = "16384"; ollama serve
OLLAMA_CONTEXT_LENGTH=16384 ollama serve
ollama pull qwen3:1.7b        # development model (laptop)
ollama pull qwen3:30b-a3b     # benchmark model (64 GB machine); record the exact tag used
```

**Hosted free tier (fallback).** Point `base_url` at the provider's OpenAI-compatible endpoint and
name the environment variable holding the key; keys are never stored in files:

```yaml
generator:
  base_url: https://api.groq.com/openai/v1
  model: <model id>
  api_key_env: GROQ_API_KEY
```

The client retries rate-limit and connection errors with exponential backoff (honouring
`Retry-After`), and every response is cached in `.cache/llm.sqlite`, so an interrupted run resumes
without repeating calls.

## Workflow

```bash
# 1. data (development subsets shown; main runs: --n 300, no --dev-extra-docs)
uv run ragbench prepare-data --dataset hotpotqa --n 20 --out data/hotpotqa_dev
uv run ragbench prepare-data --dataset multihop_rag --n 20 --dev-extra-docs 80 --out data/multihop_rag_dev

# 2. indexes (existing ones are kept; --only qdrant|graph)
uv run ragbench build-index configs/dev_hotpotqa.yaml

# 3. answers for every variant (re-use --run-name to resume an interrupted run; a changed
#    config is refused unless --force)
uv run ragbench run configs/dev_hotpotqa.yaml --run-name dev-hotpotqa

# 4. scores, judge, confidence intervals, paired comparisons
uv run ragbench evaluate results/dev-hotpotqa            # --no-judge to skip RAGAS

# 5. dashboard: results, per-question drill-down, live demo
uv run ragbench dashboard
```

Configs: `dev_hotpotqa`, `dev_multihop_rag` (laptop, small model), `hotpotqa`, `multihop_rag`
(main runs), `chunk_ablation_multihop` (128- vs 256-token chunks, dense and hybrid only).

## Results layout

```
indexes/<dataset>/index_stats.json       build time, size, LLM calls, peak memory per index
results/<run>/config.yaml                exact config of the run
results/<run>/meta.json                  git commit (+ dirty flag), models, platform, timings, peak memory
results/<run>/<variant>/outputs.jsonl    per question: answer, candidates, packed context, timings, tokens, agent trace
results/<run>/<variant>/scores.jsonl     per question metrics (after evaluate)
results/<run>/summary.{json,csv}         mean and 95 % CI per variant and metric
results/<run>/comparisons.csv            paired bootstrap differences
```

`data/`, `indexes/`, `results/` and `.cache/` are not versioned.

## Reproducibility

Temperature 0 and a fixed seed for every LLM call; fixed sampling seeds; model names and git
commit stored with each run. Hosted models can change behind the same name: record the run date
and prefer local models for the reported numbers.

## Development

```bash
uv run pytest                  # unit tests (no network, no LLM)
uv run pytest -m integration   # downloads models; graph and judge tests need a running Ollama
uv run ruff check .
```
