// Package count provides 100% pure-Go token counting, budget trimming, and
// conversation message fitting for LLM and embedding pipelines.
//
// Supported counters:
//   - Heuristic (Tier 0, zero resources)
//   - Tiktoken BPE (cl100k_base, o200k_base, r50k_base; Tier 2 Source)
//   - HuggingFace tokenizer.json BPE (Qwen, Llama, Metaspace; Tier 2 Source)
//   - SentencePiece Unigram (.model protobuf & tokenizer.json; Tier 2 Source)
//   - BERT WordPiece (vocab.txt & tokenizer.json; Tier 2 Source)
//
// All Tier 2 resources are caller-supplied via Source (io.ReaderAt + Size) and
// are never retained or closed by yuwen.
package count
