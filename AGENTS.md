# AGENTS.md

## Cloned Dependency Source

Read-only dependency source repositories are available under
`.slim/clonedeps/repos/` for inspection. Do not edit these clones.

- `.slim/clonedeps/repos/infiniflow__ragflow/` - `infiniflow/ragflow` at
  `739db5b60` (symlink to the local checkout at
  `/Users/liurui/githome/reference/ragflow`); the upstream source this library
  is derived from, so read it before reimplementing any capability.

Key entry points inside that clone:

- `internal/service/nlp/` - `wordnet.go`, `synonym.go`, `term_weight.go`,
  `query_builder.go`, `reranker.go`.
- `internal/parser/chunk/` and `internal/ingestion/component/chunker/` - chunk
  operators and chunkers.
- `internal/binding/cpp/rag_analyzer.cpp` - segmentation algorithm.
- `internal/rag/res/` - `ner.json`, `synonym.json` lexical assets.
- `internal/tokenizer/` - token counting and budget logic.

`.slim/clonedeps.json` holds the structured manifest for the same sources.
