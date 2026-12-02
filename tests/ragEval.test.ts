import test from 'node:test';
import assert from 'node:assert/strict';
import {
  recallAtK,
  precisionAtK,
  reciprocalRank,
  ndcgAtK,
  evaluateRetrieval,
  BM25Index,
  cosineSimilarity,
  denseSearch,
  reciprocalRankFusion,
  tokenizeSpanish,
  auditSpanishChunk,
} from '../src/index.ts';

test('IR metrics: Recall@K, Precision@K, MRR, NDCG@K', () => {
  const rel = ['doc-b', 'doc-d'];
  const ret = ['doc-a', 'doc-b', 'doc-c', 'doc-d'];

  assert.equal(recallAtK(rel, ret, 2), 0.5);
  assert.equal(recallAtK(rel, ret, 4), 1);
  assert.equal(precisionAtK(rel, ret, 2), 0.5);
  assert.equal(reciprocalRank(rel, ret), 0.5);
  assert.ok(ndcgAtK(rel, ret, 4) > 0.6 && ndcgAtK(rel, ret, 4) < 0.75);

  const summary = evaluateRetrieval([
    { queryId: 'q1', relevantIds: ['a'], retrievedIds: ['a', 'b'] },
    { queryId: 'q2', relevantIds: ['c'], retrievedIds: ['b', 'c'] },
  ], 2);

  assert.equal(summary.recallAtK, 1);
  assert.equal(summary.mrr, 0.75);
});

test('Spanish tokenizer folds accents while preserving exact codes', () => {
  const toks = tokenizeSpanish('Revisión de la Cláusula 14.2 y folio F-90482 en documentación.');
  assert.ok(toks.includes('revision'));
  assert.ok(toks.includes('clausula'));
  assert.ok(toks.includes('14.2'));
  assert.ok(toks.includes('f-90482'));
  assert.ok(!toks.includes('la'));
});

test('Hybrid RRF rescues exact clause match when dense vectors suffer anisotropy', () => {
  const docs = [
    { id: 'boilerplate', text: 'Cláusula general de jurisdicción aplicable a las partes.', vector: [0.90, 0.43] },
    { id: 'target', text: 'Cláusula 14.2 inciso b penalización por incumplimiento SLA.', vector: [0.89, 0.45] },
  ];
  const bm25 = new BM25Index(docs);
  const queryVec = [0.90, 0.43];

  const denseRes = denseSearch(queryVec, docs, 2);
  assert.equal(denseRes[0].id, 'boilerplate'); // Dense fooled by anisotropy

  const bm25Res = bm25.search('Cláusula 14.2 penalización SLA', 2);
  assert.equal(bm25Res[0].id, 'target');

  const fused = reciprocalRankFusion([
    { results: denseRes, weight: 1.0 },
    { results: bm25Res, weight: 1.2 },
  ]);
  assert.equal(fused[0].id, 'target');
});

test('Cosine similarity handles identical and orthogonal vectors', () => {
  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-9);
  assert.equal(cosineSimilarity([1, 0], [0, 1]), 0);
});

test('Spanish token auditor detects overhead and flags silent chunk truncation', () => {
  const text =
    'Disposiciones de carácter general aplicables a la administración de riesgos tecnológicos, criptografía y continuidad operativa. '.repeat(25);
  const res = auditSpanishChunk(text, 512);

  assert.ok(res.spanishOverheadPct > 15, `Expected >15% overhead, got ${res.spanishOverheadPct}%`);
  assert.equal(res.exceedsLimit, true);
  assert.ok(res.diacriticCount > 0);
});
