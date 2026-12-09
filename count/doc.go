// Package count implements token counting and budget control for the four
// tokenizer families the toolkit supports: cl100k BPE, HuggingFace
// tokenizer.json BPE, SentencePiece Unigram, and BERT WordPiece.
//
// It also carries the embedding token limiter, message fitting, and usage
// accounting.
//
// Derived from RAGFlow internal/tokenizer.
package count
