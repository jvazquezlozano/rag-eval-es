# rag-eval-es

Zero-dependency TypeScript toolkit for **Retrieval Evaluation (`Recall@K`, `Precision@K`, `MRR`, `NDCG@K`)**, **Hybrid Search (`BM25 + Dense + Reciprocal Rank Fusion`)**, and **Spanish BPE Token-Tax / Chunk-Overflow Auditing**.

Built for production RAG engineering in Spanish-language legal, financial, and technical corpora — where pure dense embeddings suffer from boilerplate cosine anisotropy, exact clause/folio lookup fails without lexical matching, and naive word-based chunkers silently truncate past embedding limits.

---

## Why This Exists

1. **Measure retrieval before tuning prompts:** If `Recall@5` is `0.65`, swapping LLMs will not fix the 35% of queries where the evidence never entered context.
2. **Dense vectors alone fail on exact identifiers:** Codes like `Cláusula 14.2`, `Anexo 13`, or `F-90482` require accent-folding lexical retrieval (`BM25`) fused with dense similarity via **Reciprocal Rank Fusion (RRF)**.
3. **The Spanish token tax:** Spanish technical and legal prose typically consumes **25%–35% more BPE tokens** than English equivalents due to diacritics, inflections, and long morphological stems. Chunks sized with English word heuristics frequently overflow 512-token embedders silently.

---

## Quick Start (Node 22.6+ / Node 24 — Zero Dependencies)

```bash
git clone https://github.com/jvazquezlozano/rag-eval-es.git
cd rag-eval-es

# Run unit test suite
npm test

# Run retrieval comparison & Spanish chunk-overflow demo
npm run demo
```

---

## Programmatic Usage

```ts
import {
  BM25Index,
  denseSearch,
  reciprocalRankFusion,
  evaluateRetrieval,
  auditSpanishChunk,
} from './src/index.ts';

// 1. Hybrid Retrieval (Dense + Spanish BM25 -> RRF)
const bm25 = new BM25Index(docs);
const fused = reciprocalRankFusion([
  { results: denseSearch(queryVector, docs, 50), weight: 1.0 },
  { results: bm25.search(queryText, 50), weight: 1.2 },
], { k: 60, topK: 10 });

// 2. Evaluate against a Golden Dataset
const report = evaluateRetrieval(goldenCases, 5);
// -> { cases, k: 5, recallAtK, precisionAtK, mrr, ndcgAtK }

// 3. Audit Spanish chunks against embedding model limits (e.g. 512 tokens)
const audit = auditSpanishChunk(chunkText, 512);
// -> { wordCount, estimatedEnglishTokens, estimatedSpanishBpeTokens, spanishOverheadPct, exceedsLimit }
```

---

## Project Structure

- `src/metrics.ts` — `recallAtK`, `precisionAtK`, `reciprocalRank`, `ndcgAtK`, `evaluateRetrieval`
- `src/hybrid.ts` — `tokenizeSpanish`, `BM25Index`, `cosineSimilarity`, `denseSearch`, `reciprocalRankFusion`
- `src/spanishTokens.ts` — `auditSpanishChunk` (BPE overhead & silent truncation detector)
- `src/cli.ts` — Runnable demo comparing Dense vs. BM25 vs. Hybrid RRF
- `tests/ragEval.test.ts` — Native `node:test` suite

---

## License

MIT — [Julio Vázquez Lozano](https://github.com/jvazquezlozano)
