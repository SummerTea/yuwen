# Third-party components

`yuwen` is derived from RAGFlow and carries self-contained C/C++ sources for
`tokenize` (`internal/raganalyzer/cpp/`). All other packages in `yuwen` are
pure Go using only the Go standard library; `go.mod` carries no third-party Go
module dependencies.

## 1. Derived and Modified Files

Apache License 2.0 §4(b) requires modified files to carry prominent notices.
Every modified file under `internal/raganalyzer/cpp/` retains its original
copyright header and carries a modification notice at the top of the file:

| `yuwen` file | Upstream source (`.slim/clonedeps/repos/infiniflow__ragflow/`) | Modification summary |
|---|---|---|
| `internal/raganalyzer/cpp/string_utils.h` | `internal/binding/cpp/string_utils.h` | Removed `<simde/x86/sse4.1.h>` dependency; kept x86 SSE2 fast path guarded and added portable scalar ASCII fallback for non-x86 targets. |
| `internal/raganalyzer/cpp/dart_trie.h` | `internal/binding/cpp/dart_trie.h` | Added deterministic auto-POS table persistence (`Save`/`LoadExact`/`GetOrAddPOSIndex`), unsigned-byte `Build` deduplication, empty-trie guards, and `DartsTrie::CreateOverlay`. |
| `internal/raganalyzer/cpp/darts_trie.cpp` | `internal/binding/cpp/darts_trie.cpp` | Implemented `POSTable` persistence/limits (`kMaxIndex = 126`), deduplicating `DartsTrie::Build`, and zero-copy overlay lookups. |
| `internal/raganalyzer/cpp/rag_analyzer.h` | `internal/binding/cpp/rag_analyzer.h` | Added `LoadOptions`, `LoadWithOptions`, `OverlayWord`, `CreateOverlay`, `opencc_dir_`, and `own_overlay_`. |
| `internal/raganalyzer/cpp/rag_analyzer.cpp` | `internal/binding/cpp/rag_analyzer.cpp` | Added silent `LoadWithOptions` (ASCII `[ \t]` dictionary split, deterministic auto-POS table, atomic paired `.pos` + `.trie` cache, optional OpenCC/WordNet), `CreateOverlay`, null-guarded `OpenCC`/`WordNet` call sites, and case-insensitive null-safe `Freq`. |
| `internal/raganalyzer/cpp/rag_analyzer_c_api.h` | `internal/binding/cpp/rag_analyzer_c_api.h` | Removed `ThincNER_*` exports; added `RAGLoadConfig`, `RAGWordEntry`, `RAGAnalyzer_CreateAndLoad`, `RAGAnalyzer_CreateOverlay`, `RAGAnalyzer_FreeString`. |
| `internal/raganalyzer/cpp/rag_analyzer_c_api.cpp` | `internal/binding/cpp/rag_analyzer_c_api.cpp` | Implemented `RAGAnalyzer_CreateAndLoad`, `RAGAnalyzer_CreateOverlay`, and `RAGAnalyzer_FreeString`; removed `ThincNER_*`. |
| `normalize/normalize.go` | `internal/common/string_utils.go`, `internal/service/nlp/query_builder.go` | Adapted pure-Go `FullToHalf`, `AddSpaceBetweenEngZh`, `RemoveRedundantSpaces`, and `CleanMarkdownBlock`. |
| `normalize/question.go` | `internal/service/nlp/query_builder.go` | Adapted `RmWWW` as convergent pure-Go `StripQuestionWords` with longer-prefix regex ordering. |
| `weight/calculator.go` | `internal/service/nlp/term_weight.go` | Pure-Go rewrite using consumer `Tokenizer` interface, pure-Go `math.Log10`, `fs.FS`/overlay support, recursion guards, and deterministic keyword extraction. |
| `weight/synonym.go` | `internal/service/nlp/synonym.go` | Immutable Go rewrite supporting embedded JSON, overlays, and optional WordNet fallback without Redis or logging. |
| `weight/wordnet.go` | `internal/service/nlp/wordnet.go` | Immutable eager-load WordNet 3.0 reader accepting `fs.FS` with no open file handles retained; returns all synset lemmas. |
| `weight/data/ner.json`, `weight/data/synonym.json` | `internal/rag/res/ner.json`, `internal/rag/res/synonym.json` | Verbatim Tier-1 Apache-2.0 embedded lexical assets; `weight/data/stopwords.json` extracts RAGFlow's 30 default query stopwords from `term_weight.go`. |
| `query/planner.go`, `query/es/es.go`, `query/pg/pg.go` | `internal/service/nlp/query_builder.go` | Decoupled retrieval planning (`query.Plan`) from dialect translation (`query/es`, `query/pg`, `query/fts5`). |
| `score/fusion.go` | `internal/service/nlp/reranker.go` | Adapted `Hybrid` (`HybridSimilarity`) and non-mutating `Normalize` (`NormalizeRerankScores`). |
| `internal/trie/datrie.go` | `internal/tokenizer/datrie.go` | Exported pure-Go compact double-array trie (`DoubleArray`), added bounds guards, negative-value check, `ExactMatch`, `HasPrefixAt`, and `CommonPrefixSearch`. |
| `count/bpe.go` | `internal/tokenizer/bpe.go` | Adapted HuggingFace `tokenizer.json` BPE (`Qwen`, `Llama`, `Metaspace`) to pure-Go stdlib NFC (`unicode_norm.go`) and caller-injected `Source`. |
| `count/spm.go`, `count/spm_vocab.go` | `internal/tokenizer/spm.go`, `internal/tokenizer/spm_vocab.go` | Adapted SentencePiece Unigram (`.model` protobuf + `tokenizer.json`) to `internal/trie.DoubleArray`, instance-owned `sync.Pool`, and pure-Go stdlib NFKC. |
| `count/wordpiece.go` | `internal/tokenizer/wordpiece.go` | Adapted BERT WordPiece (`vocab.txt` + `tokenizer.json`) to pure-Go stdlib `stripAccentsStd` and caller-injected `Source`. |
| `count/budget.go` | `internal/tokenizer/{trim_limit,message_fit,embedlimit}.go` | Generalized `TrimToLimit`, `EmbeddingTokenLimit`, and `FitMessages` over explicit `count.Counter` without global registry state. |
| `chunk/{preprocess,length,sentence,paragraph,delimiter,postprocess}.go` | `internal/parser/chunk/{preprocess,split,delim,postprocess}.go` | Adapted preprocessing, window/sentence/paragraph/delimiter splitting, and rune/counter-aware `Merge`/`Filter` with explicit UTF-8 offsets and `chunk.Counter`. |

Unicode character property tables in `count/unicode_norm.go` are derived from the Unicode Character Database (Unicode License v3) via Python's `unicodedata` standard module.

## 2. Vendored C/C++ Components in `internal/raganalyzer/cpp/`

| Component | Path in `yuwen` | Upstream origin | License | Notes |
|---|---|---|---|---|
| RAGFlow analyzer core (`analyzer.h`, `term.*`, `tokenizer.*`, `wordnet_lemmatizer.*`) | `internal/raganalyzer/cpp/` | `infiniflow/ragflow` `internal/binding/cpp/` | Apache-2.0 | Unmodified core implementation (`term.h` has header-only author attribution without inline license notice; `tokenizer.*` and `wordnet_lemmatizer.*` carry Apache-2.0 headers). |
| darts-clone (`darts/darts.h`) | `internal/raganalyzer/cpp/darts/` | `infiniflow/ragflow` `internal/binding/cpp/darts/` (upstream `darts-clone` 0.32) | BSD-2-Clause / LGPL-2.1 dual (unverified in vendored header; no standalone LICENSE file in upstream `internal/binding/cpp/`) | Header-only double-array trie. |
| OpenCC (`opencc/`) | `internal/raganalyzer/cpp/opencc/` | `infiniflow/ragflow` `internal/binding/cpp/opencc/` | Apache-2.0 | Traditional-to-simplified Chinese conversion engine (used when caller supplies OpenCC data). |
| RE2 (`re2/`, `util/`) | `internal/raganalyzer/cpp/re2/`, `util/` | `infiniflow/ragflow` `internal/binding/cpp/re2/`, `util/` | BSD-3-Clause (inline notices reference BSD-style LICENSE file; no standalone LICENSE file in upstream `internal/binding/cpp/`) | Regular expression engine used by `rag_analyzer.cpp`. |
| Snowball stemmers (`stemmer/`) | `internal/raganalyzer/cpp/stemmer/` | `infiniflow/ragflow` `internal/binding/cpp/stemmer/` | BSD-3-Clause (Snowball upstream, unverified locally) / Apache-2.0 (`stemmer.h`, `api.cpp`) | Multi-language stemmers (English, Dutch, German, French, etc.). |
| PCRE2 10.47 (non-JIT 8-bit UTF/UCP) | `internal/raganalyzer/cpp/pcre2/` | Official PCRE2 10.47 release tarball (`pcre2-10.47.tar.gz`) | BSD-3-Clause WITH PCRE2-exception (verified in `cpp/pcre2/LICENCE.md`) | Minimal 8-bit non-JIT C core (`SUPPORT_PCRE2_8`, `SUPPORT_UNICODE`, `PCRE2_STATIC`); replaces external `libpcre2-8`. |

## 3. Go Modules

`go.mod` imports only the Go standard library. Any PR adding a third-party
`require` directive requires an explicit architectural change.
