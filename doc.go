// Package yuwen is a Chinese-first text processing, query planning, scoring,
// and chunking toolkit intended to be imported by other Go programs.
//
// # Positioning
//
// yuwen is a library, not a service and not a command. It has no global
// mutable state, performs no implicit file or network I/O, and has no init
// side effects. Every capability is reached through an explicit constructor
// that takes its configuration and its resources from the caller.
//
// # Hybrid Cgo Isolation
//
// Package tokenize directly reuses upstream RAGFlow's C++ rag_analyzer (huqie)
// through a self-contained cgo package (internal/raganalyzer) that compiles
// all required C/C++ sources directly via go build without CMake or system
// package dependencies. Every other package in yuwen (normalize, weight,
// query, query/es, query/pg, query/fts5, score, count, chunk, pattern) is
// 100% pure Go using only the Go standard library and compiles with
// CGO_ENABLED=0. Root go.mod carries zero third-party Go module dependencies.
//
// # Concurrency and Hot Reload
//
// Values returned by constructors are immutable and safe for concurrent use by
// multiple goroutines. Returned slices are owned by the caller.
//
// tokenize.Segmenter supports fast overlay derivation via WithOverlay (sharing
// the underlying read-only base trie) and reference-counted Close, allowing host
// applications to hot-reload domain dictionaries atomically without disrupting
// in-flight calls.
//
// # Resources
//
// Large dictionaries and vocabularies are never embedded. Callers supply them
// explicitly via Config (paths for tokenize C++ assets, io.ReaderAt+Size for
// pure-Go vocabularies). See docs/design.md and docs/resources.md.
package yuwen