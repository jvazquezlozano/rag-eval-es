export interface ChunkAuditResult {
  wordCount: number;
  charCount: number;
  diacriticCount: number;
  estimatedEnglishTokens: number;
  estimatedSpanishBpeTokens: number;
  spanishOverheadPct: number;
  exceedsLimit: boolean;
  embeddingLimit: number;
}

/**
 * Estimates BPE token overhead for Spanish technical/legal text relative to English rules of thumb.
 * Spanish text typically consumes 25%-35% more BPE tokens due to diacritics, verb inflections,
 * and lower token frequency in English-dominant vocabularies.
 */
export function auditSpanishChunk(text: string, embeddingLimit = 512): ChunkAuditResult {
  const words = text.trim().split(/\s+/).filter(Boolean);
  const wordCount = words.length;
  const charCount = text.length;
  const diacritics = text.match(/[áéíóúüñÁÉÍÓÚÜÑ¿¡]/g) ?? [];
  const punctuationAndSymbols = text.match(/[{}\[\]":,;()/$%]/g) ?? [];

  // English heuristic: ~1.33 tokens per word
  const estimatedEnglishTokens = Math.ceil(wordCount * 1.33);

  // Spanish BPE heuristic: base morphological factor + diacritic split + structural symbol tax
  const longWords = words.filter((w) => w.length >= 10).length;
  const estimatedSpanishBpeTokens = Math.ceil(
    wordCount * 1.48 + diacritics.length * 0.45 + longWords * 0.55 + punctuationAndSymbols.length * 0.4,
  );

  const spanishOverheadPct =
    estimatedEnglishTokens > 0
      ? Number((((estimatedSpanishBpeTokens - estimatedEnglishTokens) / estimatedEnglishTokens) * 100).toFixed(1))
      : 0;

  return {
    wordCount,
    charCount,
    diacriticCount: diacritics.length,
    estimatedEnglishTokens,
    estimatedSpanishBpeTokens,
    spanishOverheadPct,
    exceedsLimit: estimatedSpanishBpeTokens > embeddingLimit,
    embeddingLimit,
  };
}
