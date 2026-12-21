# Retrieval Evaluation

Measured retrieval quality of Quarry's live search path on a real document,
so changes to chunking, embeddings, or search are judged by numbers rather
than assumptions.

## Method

- **Golden set:** `quarry/eval/milstd_golden.json`, 108 questions over
  `MIL-STD-40051-2D Change 1.pdf` (555 pages). Each question is anchored to the
  physical PDF page(s) that contain its answer, because chunk ids change on
  every re-chunk and pages do not. Roughly a third of the questions are
  identifier-heavy (standard numbers, element tags, table ids) to exercise
  lexical matching; the rest are paraphrased to exercise dense retrieval.
- **Hit:** a retrieved chunk whose page range overlaps an expected page
  (`page_tolerance` 0).
- **Metrics:** hit@1, hit@k (any hit in the top k), MRR, wall-clock per query.
- **Ingestion:** identical to the live server (Docling extraction →
  `HybridChunker` → section-aware consolidation). Chunks and vectors are cached
  under `quarry/eval/.cache/` so re-runs only pay for search.
- **Runner:** `scripts/eval_retrieval.py` (see `--help`). Results are written
  to `quarry/eval/results/`.

```bash
python scripts/eval_retrieval.py --pdf "MIL-STD-40051-2D Change 1.pdf" \
    --modes dense hybrid hybrid+rerank --top-k 5
```

## Results

### 2026-12-21 — MIL-STD-40051-2D Change 1, 2,509 Docling chunks, top_k=5

Embeddings: `all-MiniLM-L6-v2` (384d, heading-contextualized text).
Reranker: `ibm-granite/granite-embedding-reranker-english-r2` over a pool of
top_k × 4 fused candidates. RTX 5080.

| mode | hit@1 | hit@5 | MRR | ms/query |
|---|---|---|---|---|
| dense (previous live behavior) | 0.657 | 0.852 | 0.728 | 6 |
| hybrid (BM25 + dense, RRF) — **new default** | 0.713 | 0.898 | 0.779 | 19 |
| hybrid + reranker (opt-in) | **0.768** | **0.935** | **0.837** | 1,120 |

Reading the table:

- Hybrid search alone recovers 5 of the 16 questions dense search missed, at
  a negligible latency cost. This is the configuration shipped as default.
- The cross-encoder reranker lifts top-1 accuracy by another 5.5 points and
  cuts remaining misses from 11 to 7, at roughly a second per query on this
  machine. That is acceptable for an interactive chat turn but not for the
  diagnostics path that issues hundreds of queries, which is why it stays
  opt-in (`rerank_enabled` in Quarry settings).
- Of the 7 reranked misses, 4 retrieved the page immediately adjacent to the
  expected one (sections that straddle a page break, attributed differently
  by the fast extractor used to author the set and by Docling). Those are
  attribution noise, not retrieval failures; the true miss rate is closer to
  3 percent than 6.5.

Full per-question outcomes for this run:
`quarry/eval/results/retrieval-MIL-STD-40051-2D_Change_1-20261221-143503.json`.

### 2026-12-21 — same document after Docling 2.64 → 2.159.1 and TOC-chunk dropping (T-065/T-066)

2,477 chunks (32 fewer: dropped table-of-contents chunks plus small
extraction differences). Same embeddings and reranker.

| mode | hit@1 | hit@5 | MRR | ms/query |
|---|---|---|---|---|
| dense | 0.648 | 0.843 | 0.716 | 7 |
| hybrid (default) | 0.722 | 0.889 | 0.779 | 20 |
| hybrid + reranker (opt-in) | 0.768 | 0.935 | 0.835 | 159 |

Quality is unchanged within noise (one question moved either way per mode),
which is the point of re-running: the Docling upgrade is safe to keep. The
reranker's per-query cost dropped from 1,120 ms to 159 ms because this run
had the GPU to itself (the first run shared it with Docling's models).

Full per-question outcomes:
`quarry/eval/results/retrieval-MIL-STD-40051-2D_Change_1-20261221-152646.json`.

A further run after upgrading sentence-transformers 5.1 → 6.3 (same cached
chunks and vectors; the reranker now runs through the new `CrossEncoder`)
reproduced the hybrid and hybrid+reranker rows exactly, so that upgrade is
also kept.

## What to re-measure

Any change to these should re-run the evaluation and append a dated row:

- chunking (chunker, consolidation threshold, token budget)
- embedding model or contextualization
- search mode, RRF constant, candidate pool size, reranker model
- the golden set itself (authoring more questions, fixing page anchors)

## Known limits

- One document, one domain. The set measures the MIL-STD family of technical
  standards; a second corpus is needed before generalizing.
- Page anchoring cannot distinguish "right page, wrong paragraph". Section
  anchoring (`section` field) is recorded per question for a future stricter
  mode.
- Questions were authored by reading the document, not harvested from real
  user queries. Real queries are typically shorter; expect lower absolute
  numbers on them.
