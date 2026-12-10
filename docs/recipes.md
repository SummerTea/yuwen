# Retrieval & Reranking Recipes

`yuwen` stays intentionally schema-agnostic: it never hardcodes table names,
field names, or default boost numbers. This guide collects battle-tested field
layouts, weight presets, and pipeline patterns for common RAG and search
workloads.

---

## 1. Scenario Field & Weight Presets

**Rule of thumb:**
- **Retrieval (`query.FieldBoost`)** uses wider ratios (e.g. `30 : 10 : 2`) so
  exact title/keyword hits are prioritized into the coarse candidate pool.
- **Algorithmic reranking (`score.WeightedField`)** uses gentler ratios (e.g.
  `1.0 : 0.7 : 0.4`) so body-only matches remain calibrated in `[0, 1]` when
  blended with vector scores via `score.Hybrid`.

| Scenario | Recommended Fields | Retrieval `FieldBoost` | Rerank `WeightedField` | Notes |
|---|---|---|---|---|
| **Enterprise KB / Document RAG** (RAGFlow classic) | `important_kwd` / `question` / `title` / `summary` / `content` | `30 / 20 / 10 / 5 / 2` | `1.0 / 0.9 / 0.7 / 0.5 / 0.4` | Keeps `content >= 0.4` so chunks without manual keywords/summaries are not overly penalized |
| **FAQ / Support QA** | `question` / `aliases` / `tags` / `answer` | `30 / 25 / 15 / 2` | `1.0 / 0.9 / 0.6 / 0.3` | Heavily favors question phrasing match; `answer` serves as fallback |
| **Legal / Policy / Financial Filings** | `doc_no` / `title` / `section_path` / `content` | `40 / 15 / 8 / 2` | `1.0 / 0.8 / 0.6 / 0.4` | Isolate statute articles, stock codes, and filing IDs (`第四十四条`, `301559`) in `doc_no` |
| **Tech Docs / Ops Runbooks** | `error_code` / `symbol` / `title` / `content` | `40 / 25 / 12 / 2` | `1.0 / 0.85 / 0.7 / 0.4` | Prioritize exact error codes and config symbols (`OOMKilled`, `ef_construction`) |
| **E-Commerce / Ticketing** | `sku` / `brand` / `title` / `specs` / `description` | `50 / 20 / 15 / 8 / 1` | `1.0 / 0.8 / 0.75 / 0.6 / 0.25` | Structured attributes dominate; suppress long marketing descriptions |

---

## 2. Three-Stage Hybrid Funnel (`500 + 500 -> 50 -> 10`)

For medium-to-large corpora with a neural reranker (Cross-Encoder), use a
three-stage funnel to combine wide recall with low inference latency:

1. **Stage 1 — Wide Coarse Recall (e.g. `500` lexical + `500` vector)**:
   - Translate `query.Plan` to `es`, `pg`, or `fts5` with `[]query.FieldBoost`.
   - Run dense vector search (e.g. `pgvector` HNSW) in parallel.
2. **Stage 2 — Fast Algorithmic Rerank (`-> Top-50`, pure CPU)**:
   - Deduplicate candidates and score in memory using `score.TokenScorer.ScoreFields`
     + `score.BatchCosine` + `score.Hybrid` (or rank-based `score.RRF`).
   - Using `ScoreFields` here prevents long boilerplate documents that merely
     mention query terms in passing from tying with title/keyword-matched docs.
3. **Stage 3 — Neural Rerank (`-> Top-10`)**:
   - Send clean natural text with explicit field labels (`Title: ...\nKeywords: ...\nContent: ...`)
     to the Cross-Encoder — **do not** repeat fields or pass pre-tokenized strings.
   - Pass raw model logits through `score.Normalize` to calibrate into `[0, 1]`.
   - Optionally blend a small lexical anchor (`score.Hybrid(tokenScores, modelScores, 0.2, 0.8)`)
     and apply business boosts (`score.TimeDecay`, `score.PageRankBoost`,
     `score.TagSimilarity`, or `score.MMRWithScores`).

### End-to-End Sketch

```go
// 1. Build query plan once.
plan := planner.Build(userQuery)

// 2. Translate for your retrieval backend with custom fields & boosts.
recallFields := []query.FieldBoost{
    {Name: "important_kwd", Boost: 30},
    {Name: "question_tks", Boost: 20},
    {Name: "title_tks", Boost: 10},
    {Name: "content_ltks", Boost: 2},
}
pgQ := pg.Translate(plan, pg.Config{Fields: recallFields})
// ... execute wide PG coarse recall (e.g. LIMIT 50..500) + vector search ...

// 3. Stage 2: Multi-field algorithmic rerank (pure Go).
scorer := score.NewTokenScorerFromPlan(plan, score.TokenScoreConfig{})
fieldDocs := make([][]score.WeightedField, len(candidates))
for i, doc := range candidates {
    fieldDocs[i] = []score.WeightedField{
        {Tokens: doc.KeywordTks, Weight: 1.0},
        {Tokens: doc.QuestionTks, Weight: 0.9},
        {Tokens: doc.TitleTks, Weight: 0.7},
        {Tokens: doc.ContentTks, Weight: 0.4},
    }
}
textScores := scorer.ScoreFieldsBatch(fieldDocs)
vecScores := score.BatchCosine(queryVec, candidateVecs)
stage2 := score.Hybrid(textScores, vecScores, 0.3, 0.7)

// 4. Stage 3 (optional): Normalize neural reranker logits and blend.
modelScores := score.Normalize(rawCrossEncoderLogits)
finalScores := score.Hybrid(top50TextScores, modelScores, 0.2, 0.8)
```

---

## 3. Engine-Specific Practical Notes

- **PostgreSQL (`ts_rank`)**: Native `GIN + ts_rank` lacks corpus-level IDF,
  so long keyword-stuffed documents can crowd out top ranks under tight limits.
  Use a wider coarse cutoff (`LIMIT 50`–`500`) and rely on Stage 2
  (`TokenScorer.ScoreFields` + vector `Hybrid` / `RRF`) to recover precision.
- **SQLite FTS5 (`bm25`)**:
  - Default `tokenize='unicode61'` folds Latin diacritics (`résumés` matches
    `resumes`). If strict diacritic matching is needed (matching PG `simple`),
    create the FTS5 table with `tokenize='unicode61 remove_diacritics 0'`.
  - Use `fts5.Config{ColumnFilter: []string{"title", "summary"}}` when a query
    should restrict matching to a subset of columns dynamically.
- **Proximity semantics**: PostgreSQL `<N>` proximity is **ordered** (`A` must
  precede `B`), whereas SQLite FTS5 `NEAR("A" "B", slop)` is **unordered**.
