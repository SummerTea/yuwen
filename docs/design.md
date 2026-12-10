# Design

This document records the boundary rules, package responsibilities, and API
conventions that every package in `yuwen` follows. It is the reference for
code review: a change that violates a rule here needs a rule change first.

## 1. Constraints

1. **Hybrid pure-Go + isolated-cgo**:
   - `tokenize` directly reuses upstream RAGFlow's C++ `rag_analyzer` (`huqie`)
     via self-contained cgo inside `internal/raganalyzer`. All C/C++ sources
     (including minimal non-JIT 8-bit PCRE2 10.47) are compiled directly by the
     Go toolchain — no CMake, no `simde`, and no pre-installed system C/C++
     libraries required. Consumers only need a standard C++20 compiler.
   - Every other package in `yuwen` is **100% pure Go using only the standard
     library**, and compiles with `CGO_ENABLED=0`.
   - `go.mod` must carry zero third-party Go `require` directives.
2. **A library, not a service**: no global mutable state, no package-level
   singletons, no `init` side effects, no implicit file or network I/O, no
   environment-variable or default-path resource discovery, and no built-in
   logging.
3. **Engine-agnostic retrieval**: `yuwen` produces normalized text, weights,
   engine-independent weighted query plans, dialect strings/expressions, and
   scores. It never embeds Elasticsearch, PostgreSQL, or SQLite drivers, and
   never calls external LLM or neural reranker APIs.

## 2. Package boundaries

| Package | Responsibility | Depends on | Cgo | Resource tier |
|---|---|---|---|---|
| `tokenize` | RAGFlow `huqie` segmentation, POS tags, term frequency, fine-grained splitting, byte offsets, dynamic `WithOverlay` | `internal/raganalyzer` | Yes (isolated) | 2 |
| `normalize` | Text normalization: full-width to half-width, common trad-to-simp, whitespace/newline cleanup, Eng-ZH spacing, language detection, question-word stripping | — | No | 0 / 1 |
| `weight` | TF-IDF + NER + POS + Chinese surname + alphabetic OOV weighting, keyword extraction, synonym lookup (defines `Tokenizer`) | `normalize` | No | 1 (optional 2) |
| `query` | Engine-agnostic weighted query planning (`Plan`, `Clause`, `WeightedTerm`, `MinMatch`, `Keywords`; defines `SynonymLookup`) | `normalize`, `weight` | No | 0 |
| `query/es` | Elasticsearch / OpenSearch Lucene query string & field boost translation | `query` | No | 0 |
| `query/pg` | PostgreSQL `tsquery` (`simple`, `slop` proximity emulation, `Groups`/`MinHits`, `setweight` mapping) | `query` | No | 0 |
| `query/fts5` | SQLite FTS5 `MATCH` (`NEAR`, `Groups`/`MinHits`, `bm25()` column weights) | `query` | No | 0 |
| `score` | Pure numeric & token scoring: Unigram+Bigram `TokenScorer` (`Score`/`ScoreFields`), `Cosine`/`BatchCosine` (`float32`/`float64`), `Hybrid`, `RRF`, `Normalize`, `MMR`, `TimeDecay`, `PageRankBoost`, `TagSimilarity` | `weight`, `query` | No | 0 |
| `count` | Pure-Go token counting (BPE, SentencePiece, WordPiece, heuristic) + `TrimToLimit` and `FitMessages` | `internal/trie` | No | 0 / 2 |
| `chunk` | Document chunking: length, sentence, paragraph, delimiter, recursive, Markdown headers, Chinese legal/official bullets, Markdown table-to-KV, cascade pipeline, merge & filter (defines `Counter`) | `normalize` | No | 0 |
| `pattern` | Pure RE2 entity extraction (`Email`, `URL`, `IPv4`, `CNIDCard` with checksum, `CNPhone`) and offset-based `Redact` | — | No | 0 |
| `internal/raganalyzer` | Self-contained cgo wrapper and vendored C/C++ sources for RAGFlow `RAGAnalyzer` | — | Yes | — |
| `internal/trie` | Pure-Go double-array trie (for `count` SentencePiece etc.) | — | No | — |
| `internal/asset` | `fs.FS` / `io.ReaderAt` validation and loading helpers | — | No | — |

### Dependency rules

- Dependencies point one way only and are strictly acyclic.
- `tokenize` must remain the **only** package importing `internal/raganalyzer`
  (and therefore the only cgo-dependent capability package).
- Consumer packages (`weight`, `query`, `chunk`) interact with external or sibling
  providers through small consumer-defined interfaces (1–3 methods) so callers
  can plug in `tokenize`, pure-Go custom tokenizers, or mock fixtures.
- `chunk` is a top-level consumer and must not be imported by other capability
  packages.
- `internal/` holds abstractions with clear internal isolation or shared reuse;
  data tables live with the package that consumes them.

### Rejected boundaries

| Rejected | Reason |
|---|---|
| `dict` as a standalone package | Turns data into a dependency hub; resources belong to their consuming package. |
| Storage clients (`es`, `pg`, `sqlite` drivers) | Application infrastructure, not text processing; query dialect packages emit expressions only. |
| LLM / neural reranker HTTP clients | Network, credentials, retries, streaming, and prompt drift belong to the application. |
| Application-record reranking (`map[string]any`) | `score` operates only on slices, weights, and numeric primitives; callers map their own records. |
| Heavy binary document parsers (PDF/DOCX/XLSX) | Heavy dependencies; out of scope for `yuwen`. |

## 3. Resources

Three tiers, decided by size, format stability, and license:

| Tier | Criterion | Handling |
|---|---|---|
| 0 | No resource | Pure algorithm |
| 1 | Under 1 MB, compatible license | `//go:embed` in the consuming package, overridable via `Config` |
| 2 | Over 1 MB, C++ asset tree, or varying vocabulary/format | Caller-supplied only. No default, no environment variable, no path search |

Tier 2 contracts:

- **Pure-Go large vocabularies** (`count`, optional `weight` WordNet): supplied
  via `io.ReaderAt` + size (or `fs.FS` where directory-structured), validated at
  construction time, never closed or retained past construction.
- **`tokenize` C++ dictionary directory / files**: supplied explicitly via
  `tokenize.Config` (`DictPath`, optional `POSPath`, `CachePath`, `WordNetDir`,
  `OpenCCDir`). When `DictPath` is a directory, lookup stays strictly within
  that caller-provided directory (`rag/huqie.txt` or `huqie.txt`, etc.). Missing
  required files return an error from `New`; never read environment variables or
  search global system paths.
- Every tier 2 resource is registered in [docs/resources.md](resources.md).

## 4. API conventions

### Constructors and Configuration

- Stateless transforms are package-level functions.
- Resource-free configurable types make the zero value usable or accept an
  explicit `Config` struct in `New(cfg)`.
- Resource-backed types require `New(cfg)` and fail loudly on invalid or missing
  inputs; silent degradation is forbidden.
- Explicit `Config` structs (comparable, printable, JSON-serializable). Build-time
  per-call overrides may use clean option types where appropriate (e.g., `query.BuildOption`).

### Context and Errors

- Pure-CPU APIs do not take `context.Context`.
- Sentinel errors with `%w` wrapping; error strings are lowercase, carry the
  package prefix (e.g. `yuwen/tokenize: ...`), and have no trailing punctuation.
- The library never logs to stdout/stderr (including vendored C/C++ paths).

### Return values and Ownership

- Return slices of value types with exported fields.
- Never return maps in public query/scoring results; output order must be
  deterministic (map iteration order must never leak into output).
- Returned slices are owned by the caller and never retained or reused silently.

### Concurrency and Hot Reload

- Every constructed object (`Segmenter`, `Calculator`, `Synonym`, `Planner`,
  `TokenScorer`, chunkers) is **immutable after construction and safe for
  concurrent use** by multiple goroutines.
- Dynamic dictionary updates never mutate live state in place:
  - `tokenize.Segmenter.WithOverlay(ov)` shares the read-only base `DartsTrie`
    and builds a small overlay trie in milliseconds.
  - `Segmenter.Close()` uses an atomic reference count so callers can hot-swap
    snapshots with `atomic.Pointer.Swap(next)` and immediately call `old.Close()`
    without racing or corrupting in-flight `Segment` / `FineGrained` / `Lookup`
    calls.

## 5. Testability

- Consumer-defined interfaces (`chunk.Counter`, `weight.Tokenizer`,
  `query.SynonymLookup`) allow unit tests in pure-Go packages to run without cgo
  or large dictionaries.
- `tokenize` unit tests use miniature `huqie.txt` fixtures in `t.TempDir()`.
- Tests requiring the full multi-megabyte `huqie.txt`, WordNet, or model
  vocabularies are gated behind `//go:build integration`.
- Every concurrency-sensitive path (especially `tokenize` pooling and hot-reload
  `WithOverlay` + `Close`) must pass under `go test -race`.
