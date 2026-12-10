// Package score provides pure-Go numeric, lexical, diversity, fusion, and
// feature scoring primitives for retrieval reranking:
//
//   - Vector similarity: Cosine, BatchCosine (generic over float32 / float64)
//   - Token similarity: Unigram + adjacent Bigram weighted coverage (TokenScorer)
//   - Score fusion & calibration: Hybrid, RRF, Normalize
//   - Diversity reranking: MMR, MMRWithScores
//   - Feature boosts: TimeDecay, PageRankBoost, TagSimilarity
package score
