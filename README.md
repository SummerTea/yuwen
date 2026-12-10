# yuwen

A Go toolkit for Chinese-first RAG text processing, query planning, scoring, and
document chunking, designed to be imported by other Go programs.

`yuwen` is a **library, not a service**: no global state, no package-level
singletons, no implicit I/O, no environment-variable lookup, and zero third-party
Go dependencies.

- **`tokenize`** directly reuses RAGFlow's C++ `rag_analyzer` (`huqie`) via
  self-contained cgo (including vendored non-JIT 8-bit PCRE2) — no CMake and no
  pre-installed system C/C++ libraries needed, only a standard C++20 toolchain.
- **All other packages** (`normalize`, `weight`, `query`, `query/es`, `query/pg`,
  `query/fts5`, `score`, `chunk`, `count`, `pattern`) are **100% pure Go** using
  only the Go standard library and work with `CGO_ENABLED=0`.

## Packages

| Package | Purpose | Cgo |
|---|---|---|
| `tokenize` | RAGFlow `huqie` segmentation, POS, term freq, fine-grained split, offsets, dynamic `WithOverlay` | Yes (isolated) |
| `normalize` | Full/half-width, common trad/simp, whitespace cleanup, Eng-ZH spacing, language detection, question stripping | No |
| `weight` | TF-IDF + NER + POS + Chinese surname + OOV weighting, keywords, synonym expansion | No |
| `query` | Engine-agnostic standard weighted query IR (`Plan`) | No |
| `query/es` | Elasticsearch / OpenSearch Lucene DSL translation from `query.Plan` | No |
| `query/pg` | PostgreSQL `tsquery` (`Groups`, `MinHits`, `setweight` mapping) from `query.Plan` | No |
| `query/fts5` | SQLite FTS5 `MATCH` (`NEAR`, `Groups`, `MinHits`, `bm25` weights) from `query.Plan` | No |
| `score` | Unigram+Bigram `TokenScorer` (`Score`/`ScoreFields`), `Cosine`/`BatchCosine`, `Hybrid`, `RRF`, `Normalize`, `MMR`, `TimeDecay`, `PageRankBoost` | No |
| `count` | Pure-Go token counting (BPE, SentencePiece, WordPiece, heuristic) + `TrimToLimit`, `FitMessages` | No |
| `chunk` | Length, sentence, paragraph, delimiter, recursive, Markdown headers, legal/official bullets, table-to-KV, pipeline | No |
| `pattern` | RE2 rule extraction (`Email`, `URL`, `IPv4`, `CNIDCard`, `CNPhone`) and offset `Redact` | No |

## Quick taste (`tokenize`)

```go
seg, err := tokenize.New(tokenize.Config{
    DictPath:  "/path/to/dict_dir", // containing rag/huqie.txt (or direct file path)
    CachePath: "/tmp/huqie.trie",   // optional; omit for pure in-memory build
})
if err != nil {
    return err
}
defer seg.Close()

tokens := seg.Segment("自然语言处理与向量检索")
fine := seg.FineGrained(tokenize.Texts(tokens))

// Hot-reload domain terms without rebuilding the base trie:
next, err := seg.WithOverlay(tokenize.Overlay{
    Add: []tokenize.WordEntry{{Word: "向量检索", Freq: 5000, POS: "n"}},
})
```

## Quick taste (Pure Go, `CGO_ENABLED=0`: `chunk` + `count` + `pattern`)

```go
var est count.Heuristic
pipe := chunk.NewCascade(chunk.CascadeConfig{
    Size:    512,
    Overlap: 64,
    Counter: &est, // or *count.Tiktoken / *count.SentencePiece / *count.WordPiece
})
chunks := pipe.Chunk(markdownDoc)

masked, matches := pattern.RedactText(chunks[0].Text, pattern.DefaultMask)
```

## Documentation

- [docs/design.md](docs/design.md) — package boundaries, hybrid cgo isolation, concurrency & hot-reload contract
- [docs/recipes.md](docs/recipes.md) — field weight presets by scenario, 3-stage hybrid funnel, and engine notes
- [docs/resources.md](docs/resources.md) — dictionary/vocabulary resource tiers and formats
- [docs/third-party.md](docs/third-party.md) — upstream RAGFlow & third-party component inventory

## Attribution

`yuwen` is derived from [RAGFlow](https://github.com/infiniflow/ragflow),
Copyright 2026 The InfiniFlow Authors, licensed under the Apache License 2.0.
See [NOTICE](NOTICE) and [docs/third-party.md](docs/third-party.md).

## License

Apache License 2.0. See [LICENSE](LICENSE).
