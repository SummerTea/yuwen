// Package fts5 translates engine-agnostic query.Plan values into SQLite FTS5
// MATCH expressions, NEAR/phrase queries, minimum-should-match clause groups,
// and bm25() column weight vectors.
//
// It produces expressions and column weights only and never embeds a SQLite
// driver.
package fts5
