export interface IndexedDoc {
  id: string;
  text: string;
  vector?: number[];
}

export interface RankedResult {
  id: string;
  score: number;
}

const ES_STOPWORDS = new Set([
  'el', 'la', 'los', 'las', 'un', 'una', 'unos', 'unas', 'de', 'del', 'al',
  'y', 'o', 'en', 'por', 'para', 'con', 'sin', 'que', 'se', 'su', 'sus',
  'es', 'son', 'fue', 'como', 'mas', 'pero', 'a', 'ante', 'bajo', 'sobre',
]);

/** Accent-folding Spanish tokenizer that preserves alphanumeric codes (e.g. F-90482, 14.2) */
export function tokenizeSpanish(text: string): string[] {
  const normalized = text
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '');

  const raw = normalized.match(/[a-z0-9]+(?:[.\-_][a-z0-9]+)*/g) ?? [];
  return raw.filter((tok) => tok.length > 1 && !ES_STOPWORDS.has(tok));
}

export function cosineSimilarity(a: number[], b: number[]): number {
  if (a.length !== b.length || a.length === 0) return 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom === 0 ? 0 : dot / denom;
}

export class BM25Index {
  private docs: { id: string; tokens: string[]; tf: Map<string, number> }[] = [];
  private df = new Map<string, number>();
  private avgDocLen = 0;
  private k1: number;
  private b: number;

  constructor(docs: IndexedDoc[], options?: { k1?: number; b?: number }) {
    this.k1 = options?.k1 ?? 1.5;
    this.b = options?.b ?? 0.75;

    let totalLen = 0;
    for (const d of docs) {
      const tokens = tokenizeSpanish(d.text);
      totalLen += tokens.length;
      const tf = new Map<string, number>();
      for (const tok of tokens) {
        tf.set(tok, (tf.get(tok) ?? 0) + 1);
      }
      for (const uniqueTok of tf.keys()) {
        this.df.set(uniqueTok, (this.df.get(uniqueTok) ?? 0) + 1);
      }
      this.docs.push({ id: d.id, tokens, tf });
    }
    this.avgDocLen = docs.length > 0 ? totalLen / docs.length : 1;
  }

  search(query: string, topK = 10): RankedResult[] {
    const qTokens = tokenizeSpanish(query);
    const N = this.docs.length;
    const scores: RankedResult[] = [];

    for (const d of this.docs) {
      let score = 0;
      const dl = d.tokens.length;
      for (const qt of qTokens) {
        const freq = d.tf.get(qt) ?? 0;
        if (freq === 0) continue;
        const df = this.df.get(qt) ?? 0;
        const idf = Math.log(1 + (N - df + 0.5) / (df + 0.5));
        const num = freq * (this.k1 + 1);
        const den = freq + this.k1 * (1 - this.b + this.b * (dl / this.avgDocLen));
        score += idf * (num / den);
      }
      if (score > 0) scores.push({ id: d.id, score });
    }

    scores.sort((a, b) => b.score - a.score);
    return scores.slice(0, topK);
  }
}

export function denseSearch(queryVector: number[], docs: IndexedDoc[], topK = 10): RankedResult[] {
  const scores: RankedResult[] = [];
  for (const d of docs) {
    if (!d.vector) continue;
    scores.push({ id: d.id, score: cosineSimilarity(queryVector, d.vector) });
  }
  scores.sort((a, b) => b.score - a.score);
  return scores.slice(0, topK);
}

/**
 * Reciprocal Rank Fusion (RRF): combines multiple ranked lists cleanly
 * without requiring score calibration across BM25 and Dense similarity scales.
 */
export function reciprocalRankFusion(
  rankedLists: { results: RankedResult[]; weight?: number }[],
  options?: { k?: number; topK?: number },
): RankedResult[] {
  const k = options?.k ?? 60;
  const topK = options?.topK ?? 10;
  const fused = new Map<string, number>();

  for (const list of rankedLists) {
    const w = list.weight ?? 1.0;
    list.results.forEach((item, idx) => {
      const rank = idx + 1;
      fused.set(item.id, (fused.get(item.id) ?? 0) + w / (k + rank));
    });
  }

  return Array.from(fused.entries())
    .map(([id, score]) => ({ id, score }))
    .sort((a, b) => b.score - a.score)
    .slice(0, topK);
}
