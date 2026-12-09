# yuwen

A Go toolkit for Chinese-first text processing.

`yuwen` covers the text pipeline a retrieval system needs: segmentation,
normalization, lexical resources, chunking, token counting, term weighting,
query construction, result scoring, graph scoring, and LLM-backed extraction.
Everything runs on CPU; model access goes through OpenAI-compatible HTTP
endpoints.

## Status

Scaffold. The package layout and the capability inventory in
[docs/capabilities.md](docs/capabilities.md) are settled; implementations are
being ported in batches.

## Packages

| Package | Purpose |
|---|---|
| `huqie` | Chinese word segmentation |
| `normalize` | Text normalization, stemming, lemmatization |
| `dict` | Lexical resources (WordNet, synonyms, entity types) |
| `chunk` | Document chunking |
| `count` | Token counting and budget control |
| `weight` | Term weighting and keyword extraction |
| `query` | Query construction and result scoring |
| `graph` | Knowledge-graph scoring |
| `extract` | LLM-backed extraction |
| `llm` | OpenAI-compatible model client |

## Install

```bash
go get github.com/SummerTea/yuwen
```

## Attribution

`yuwen` is derived from [RAGFlow](https://github.com/infiniflow/ragflow),
Copyright 2026 The InfiniFlow Authors, licensed under the Apache License 2.0.
See [NOTICE](NOTICE) for details and [docs/third-party.md](docs/third-party.md)
for the third-party component inventory.

## License

Apache License 2.0. See [LICENSE](LICENSE).
