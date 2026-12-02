export interface RetrievalCase {
  queryId: string;
  /** Ground-truth relevant document or chunk IDs */
  relevantIds: string[];
  /** Ranked retrieved IDs returned by your retriever (best first) */
  retrievedIds: string[];
}

export interface EvalSummary {
  cases: number;
  k: number;
  recallAtK: number;
  precisionAtK: number;
  mrr: number;
  ndcgAtK: number;
}

export function recallAtK(relevantIds: string[], retrievedIds: string[], k: number): number {
  if (relevantIds.length === 0 || k <= 0) return 0;
  const relSet = new Set(relevantIds);
  const topK = retrievedIds.slice(0, k);
  let hits = 0;
  for (const id of topK) {
    if (relSet.has(id)) hits++;
  }
  return hits / relSet.size;
}

export function precisionAtK(relevantIds: string[], retrievedIds: string[], k: number): number {
  if (k <= 0) return 0;
  const relSet = new Set(relevantIds);
  const topK = retrievedIds.slice(0, k);
  if (topK.length === 0) return 0;
  let hits = 0;
  for (const id of topK) {
    if (relSet.has(id)) hits++;
  }
  return hits / topK.length;
}

export function reciprocalRank(relevantIds: string[], retrievedIds: string[]): number {
  const relSet = new Set(relevantIds);
  for (let i = 0; i < retrievedIds.length; i++) {
    if (relSet.has(retrievedIds[i])) {
      return 1 / (i + 1);
    }
  }
  return 0;
}

export function ndcgAtK(relevantIds: string[], retrievedIds: string[], k: number): number {
  if (relevantIds.length === 0 || k <= 0) return 0;
  const relSet = new Set(relevantIds);
  const topK = retrievedIds.slice(0, k);

  let dcg = 0;
  for (let i = 0; i < topK.length; i++) {
    if (relSet.has(topK[i])) {
      dcg += 1 / Math.log2(i + 2);
    }
  }

  const idealCount = Math.min(relSet.size, k);
  let idcg = 0;
  for (let i = 0; i < idealCount; i++) {
    idcg += 1 / Math.log2(i + 2);
  }
  return idcg === 0 ? 0 : dcg / idcg;
}

export function evaluateRetrieval(cases: RetrievalCase[], k = 5): EvalSummary {
  if (cases.length === 0) {
    return { cases: 0, k, recallAtK: 0, precisionAtK: 0, mrr: 0, ndcgAtK: 0 };
  }
  let sumRecall = 0;
  let sumPrecision = 0;
  let sumMrr = 0;
  let sumNdcg = 0;

  for (const c of cases) {
    sumRecall += recallAtK(c.relevantIds, c.retrievedIds, k);
    sumPrecision += precisionAtK(c.relevantIds, c.retrievedIds, k);
    sumMrr += reciprocalRank(c.relevantIds, c.retrievedIds);
    sumNdcg += ndcgAtK(c.relevantIds, c.retrievedIds, k);
  }

  const n = cases.length;
  return {
    cases: n,
    k,
    recallAtK: Number((sumRecall / n).toFixed(4)),
    precisionAtK: Number((sumPrecision / n).toFixed(4)),
    mrr: Number((sumMrr / n).toFixed(4)),
    ndcgAtK: Number((sumNdcg / n).toFixed(4)),
  };
}
