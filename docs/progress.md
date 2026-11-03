# Progress report

Status as of 3 November 2026. Project: *Comparative Analysis of Retrieval-Augmented Generation
Architectures* (BME TMIT semester project, supervisor Dr. Szűcs Gábor).

## Where the project stands

The benchmark framework is implemented, tested and merged into `main` (commit `cc406d3`). It
covers everything the work plan asks for on the implementation side: dense, hybrid and graph
retrieval, cross-encoder reranking, an agentic pipeline, automatic evaluation and a dashboard.
The retrieval half has already run on real data. The parts that need a language model at run
time (graph indexing, the agent and the LLM judge) have only been exercised with a scripted fake
model so far, because no LLM runtime is installed on the development laptop yet. That run is
the next step and it gates the benchmark phase.

Against the work plan schedule this means implementation (12 to 30 October) is complete, and the
benchmark runs planned for 2 to 13 November have not started. The delay is a few days and comes
from the hardware situation described below, not from open implementation work.

## Constraints that shaped the design

Two constraints drove most decisions. First, the project has no budget for paid APIs, so every
model has to be free and preferably local. Second, development happens on an ordinary laptop
(Intel i5-1335U, 16 GB RAM, no CUDA GPU), while the main experiments will run on a 64 GB M5 Pro
MacBook that arrives in mid November.

As a result the framework avoids PyTorch entirely. Embeddings (`BAAI/bge-small-en-v1.5`), BM25
sparse vectors and the cross-encoder (`BAAI/bge-reranker-base`) run on ONNX through fastembed,
and Qdrant runs in embedded local mode, so no Docker or server is needed. All LLM traffic goes
through one OpenAI-compatible client. Locally that means Ollama (`qwen3:1.7b` for development,
`qwen3:30b-a3b` for the main runs); if the Mac arrives late, the same client can point at a free
hosted tier by changing two lines of config.

## What gets compared

| Variant | Retrieval | Reranking |
|---|---|---|
| `closed_book` | none, the model answers from its own knowledge | |
| `dense`, `dense_rerank` | dense vectors in Qdrant | no / cross-encoder |
| `hybrid`, `hybrid_rerank` | BM25 and dense, reciprocal rank fusion | no / cross-encoder |
| `graph`, `graph_rerank` | LightRAG knowledge graph, hybrid mode | no / cross-encoder |
| `agentic` | LangGraph agent choosing between the three retrievers | cross-encoder |

The closed-book baseline was added beyond the work plan. Without it there is no way to tell how
much of a variant's score comes from retrieval and how much the model already knew, and every
other variant is statistically compared against it.

The agent decomposes the question, routes each sub-question to one of the retrievers, checks
whether the collected evidence is sufficient and searches again if not (at most three steps).
Every step is logged with its input, output and duration, so the agent's behaviour can be
inspected question by question.

## Keeping the comparison fair

An architecture comparison is only meaningful if the variants differ in retrieval and nothing
else. All variants therefore share the same generator model, the same answer prompt and, most
importantly, the same final context budget of 2000 tokens. Graph entity and relation summaries
count against that budget and may use at most half of it. The agent may search several times
but answers from the same budget; its extra searching shows up as cost (LLM calls, tokens,
latency) rather than as a larger context. LightRAG's indexing and the agent's internal reasoning
calls use the same generator model, so no variant gets a stronger model behind the scenes.

Reproducibility follows from temperature 0, a fixed seed, fixed sampling seeds and a persistent
response cache. Each run stores its exact config, the git commit (with a dirty flag), model names
and platform. Runs can be resumed after an interruption, and since the code review a resumed run
refuses to continue if its config has changed, so outputs from two configurations can never be
scored as one experiment.

## Data

Two standard multi-hop benchmarks were chosen, both available on Hugging Face.

**HotpotQA** (distractor setting, validation split, 7405 questions) has multi-hop questions over
Wikipedia paragraphs with annotated supporting facts, which give document-level retrieval gold.
For each experiment a closed corpus is built from the gold and distractor paragraphs of the
sampled questions.

**MultiHop-RAG** (609 news articles, 2556 questions) was built for evaluating RAG systems and
has four question types: comparison (856), inference (816), temporal (583) and null (301). Null
questions have no supporting evidence; they are kept for answer scoring and excluded from
retrieval metrics.

Questions are sampled stratified by type with a fixed seed. Development subsets of 20 questions
each are prepared locally (HotpotQA with 192 documents, MultiHop-RAG with 116 documents: the gold
articles plus 80 random ones). The main runs will use 300 questions per dataset.

## Evaluation

Retrieval is scored at document level with Recall@k, MRR and nDCG@k for k = 2, 5 and 10, plus
the recall of the context the generator actually received. Answers are scored with exact match,
token F1 (official HotpotQA normalisation) and answer containment. RAGAS supplies three
judge-based metrics: faithfulness, answer relevancy and context precision. Efficiency is
measured per question (latency per stage, LLM calls, prompt and completion tokens) and per index
(build time, size on disk, memory).

Every metric is reported with a bootstrap 95% confidence interval. Paired bootstrap tests compare
each variant with the closed-book baseline and each reranked variant with its base, which
directly answers the work plan's question about the effect of reranking.

## First measurements

The retrieval side was run on the development subsets with the real embedding models. Building
the Qdrant index took 26 s for HotpotQA (192 chunks) and 103 s for MultiHop-RAG (1241 chunks of
256 tokens), with a peak memory of about 1.5 GB.

| Recall@5 | dense | hybrid |
|---|---|---|
| HotpotQA | 0.88 | 0.88 |
| MultiHop-RAG | 0.63 | 0.71 |

Twenty questions are far too few for conclusions, but the pattern is plausible. HotpotQA
questions share many words with their Wikipedia paragraphs, so lexical matching adds little.
MultiHop-RAG questions name specific outlets, dates and entities spread over long news articles,
where exact term matching helps. Whether this holds at 300 questions is one of the things the
main run will show.

## Problems found along the way

A few issues were worth more than the time they cost, because they would have corrupted results
without raising any error.

**LightRAG and document identity.** LightRAG keeps only the basename of the `file_path` it is
given and silently deduplicates documents with the same basename. Using document titles as paths
would have truncated HotpotQA titles such as "AC/DC" and dropped one of any two titles ending in
the same segment, which makes graph retrieval metrics wrong for exactly those questions. Documents
now get a hashed, path-safe alias and a mapping back to the original id.

**Silent indexing failures.** When an LLM call fails during graph extraction, LightRAG marks the
document as failed instead of raising, and never retries it. An index could have looked complete
while missing documents. The build now checks every document's status, refuses to mark a partial
index as finished and retries failed documents on the next run. LightRAG also keeps its storage
in process-wide global state, which surfaced while testing this and is now reset when an index is
closed.

**A metric bug.** Answer containment originally matched substrings, so "I don't know" counted as
containing the gold answer "no". HotpotQA comparison questions often have yes or no answers, and
refusals are most common in the weakest variants, so this would have flattered exactly the wrong
side of the comparison. Matching is now on whole tokens.

**Cache and latency.** The response cache makes reruns free, but a cached call also looks
instantaneous, and two variants that issue the same LLM call share its cost. Each output now
records how many of its calls were cache hits together with the original latency of those calls.
Latency figures for the report will come from runs with a fresh cache.

**Memory per variant.** Process memory includes every model loaded by earlier variants, so the
last variant always looked the most expensive. Each variant now also reports how much memory it
added itself.

**Dependency friction.** RAGAS 0.3.1 imports a module that `langchain-community` 0.4 removed, and
newer RAGAS versions conflict with the CLI library, so `langchain-community` is pinned to 0.3.x.
LightRAG deep-copies its configuration, which failed on callbacks that held a reference to an
event loop; the model adapters are now plain closures.

These came out of a full review of the code before merging. Smaller findings from that review are
recorded and left for later, the ones that can affect reported numbers first: recording when a
reasoning model runs out of tokens, tolerating a truncated last line in an interrupted output
file, putting the title into HotpotQA document text as MultiHop-RAG already does, and a
multiple-comparison correction for the paired tests.

## Tooling

The command-line interface covers the whole workflow: `prepare-data`, `build-index`, `run`,
`evaluate` and `dashboard`. The Streamlit dashboard has three pages. The results page shows the
metric table, charts with confidence intervals, latency broken down by stage and the paired
comparisons, filterable by question type. The drill-down page shows one question across all
variants with retrieved candidates (gold documents marked), the packed context, timings and the
agent trace, and can filter to questions where variants disagree or all of them fail. That page is
meant as the main tool for the qualitative error analysis. The live demo page answers a typed
question with selected variants side by side.

The code base has 73 unit tests that run without network or LLM, plus integration tests for the
parts that need real models.

## Next steps

1. Install Ollama on the laptop and run all eight variants and the judge on both development
   subsets. This is the first real test of graph indexing, the agent and RAGAS, and it gives the
   per-document cost of graph indexing needed to plan the main run.
2. Fix the deferred issues that can affect reported numbers.
3. Run the main experiments on the Mac: 300 questions per dataset with `qwen3:30b-a3b`, plus the
   chunk size ablation (128 versus 256 tokens) on MultiHop-RAG. If the Mac is delayed, a free
   hosted model is the fallback.
4. Qualitative error analysis using the drill-down page, grouping failures by cause: missing
   evidence, wrong decomposition, unsupported answers.
5. Draft report (planned for 16 to 20 November), then revisions and slides before the defence
   in the week of 7 December.
