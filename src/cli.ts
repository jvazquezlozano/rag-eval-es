import { BM25Index, denseSearch, reciprocalRankFusion } from './hybrid.ts';
import { evaluateRetrieval } from './metrics.ts';
import { auditSpanishChunk } from './spanishTokens.ts';

const corpus = [
  {
    id: 'doc-anexo13',
    text: 'Anexo 13 CNBV: controles de ciberseguridad, plan de continuidad operativa BCP/DRP y bitácora de incidentes para Instituciones de Tecnología Financiera.',
    vector: [0.88, 0.42, 0.15, 0.10],
  },
  {
    id: 'doc-clausula14',
    text: 'Cláusula 14.2 inciso b del contrato marco: penalización por incumplimiento de SLA superior a cuatro horas hábiles consecutivas.',
    vector: [0.85, 0.44, 0.18, 0.12], // High cosine anisotropy with doc-anexo13
  },
  {
    id: 'doc-factura',
    text: 'Conciliación fiduciaria mensual correspondiente al folio F-90482 por concepto de aforo vehicular y mantenimiento carretero.',
    vector: [0.22, 0.89, 0.35, 0.14],
  },
  {
    id: 'doc-generico',
    text: 'Cláusula general de jurisdicción, comparecen las partes declarando plena capacidad legal para obligarse conforme a derecho.',
    vector: [0.87, 0.43, 0.17, 0.11], // Boilerplate legal noise
  },
];

const bm25 = new BM25Index(corpus);

const queries = [
  {
    id: 'q1',
    text: 'Cláusula 14.2 inciso b penalización SLA',
    vector: [0.87, 0.43, 0.16, 0.11], // Dense alone gets confused by legal boilerplate
    relevant: ['doc-clausula14'],
  },
  {
    id: 'q2',
    text: 'folio F-90482 conciliación fiduciaria',
    vector: [0.25, 0.88, 0.32, 0.15],
    relevant: ['doc-factura'],
  },
  {
    id: 'q3',
    text: 'Anexo 13 CNBV continuidad operativa BCP',
    vector: [0.88, 0.42, 0.16, 0.11],
    relevant: ['doc-anexo13'],
  },
  {
    id: 'q4',
    text: 'multa por demora en disponibilidad del servicio', // Semantic paraphrase: zero lexical overlap with doc-clausula14
    vector: [0.85, 0.44, 0.18, 0.12],
    relevant: ['doc-clausula14'],
  },
];

const denseCases = queries.map((q) => ({
  queryId: q.id,
  relevantIds: q.relevant,
  retrievedIds: denseSearch(q.vector, corpus, 3).map((r) => r.id),
}));

const bm25Cases = queries.map((q) => ({
  queryId: q.id,
  relevantIds: q.relevant,
  retrievedIds: bm25.search(q.text, 3).map((r) => r.id),
}));

const hybridCases = queries.map((q) => ({
  queryId: q.id,
  relevantIds: q.relevant,
  retrievedIds: reciprocalRankFusion([
    { results: denseSearch(q.vector, corpus, 4), weight: 1.0 },
    { results: bm25.search(q.text, 4), weight: 1.35 },
  ], { k: 10, topK: 3 }).map((r) => r.id),
}));

console.log('=== rag-eval-es · Retrieval Comparison (Top-1 / Top-3) ===');
console.table({
  'Dense Only (anisotropic legal)': evaluateRetrieval(denseCases, 1),
  'BM25 Only (Spanish lexical)': evaluateRetrieval(bm25Cases, 1),
  'Hybrid RRF (Dense + BM25)': evaluateRetrieval(hybridCases, 1),
});

const legalSample =
  'Cláusula Décimo Cuarta. Las Instituciones de Tecnología Financiera deberán mantener bitácoras inmutables, cifrado en tránsito y reposo, planes de continuidad operativa y gestión periódica de vulnerabilidades conforme a las disposiciones aplicables del Anexo 13. '.repeat(12);

console.log('\n=== Spanish Token-Tax & Chunk-Overflow Audit (limit=512 tokens) ===');
console.log(auditSpanishChunk(legalSample, 512));
