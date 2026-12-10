// Package weight computes term weights (BM25-style dual IDF modulated by
// named-entity types, POS tags, optional Chinese surname detection, and
// alphabetic OOV heuristics), extracts keywords, and provides synonym lookup
// with optional WordNet fallback.
//
// All code in weight is 100% pure Go using only the Go standard library and
// interacts with arbitrary tokenizers (including *tokenize.Segmenter) through
// the small consumer-side Tokenizer interface.
package weight
