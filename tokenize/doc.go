// Package tokenize provides Chinese-first word segmentation, part-of-speech
// tagging, dictionary frequency lookup, fine-grained splitting, and byte
// offset tracking powered by RAGFlow's C++ rag_analyzer (huqie).
//
// # Resources
//
// Dictionaries are never embedded. Callers must pass explicit paths via
// [Config] (at minimum DictPath, pointing to huqie.txt or a directory
// containing rag/huqie.txt). Optional OpenCC, WordNet, POS definition, and
// trie cache paths are configured explicitly in [Config]; no environment
// variables or global paths are consulted.
//
// # Concurrency and Hot Reload
//
// A [Segmenter] is immutable after [New] and safe for concurrent use by
// multiple goroutines. Slices returned by its methods are owned by the caller
// and never reused by the Segmenter.
//
// Dynamic dictionary updates use [Segmenter.WithOverlay], which shares the
// base Segmenter's read-only double-array trie and lemmatizer while compiling
// only the overlay delta. [Segmenter.Close] is idempotent and reference-counted
// across in-flight calls, so callers may swap active instances via
// atomic.Pointer.Swap and immediately call old.Close() without disrupting
// concurrent callers.
package tokenize
