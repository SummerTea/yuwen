// Package pg translates engine-agnostic query.Plan values into PostgreSQL
// full-text search tsquery expressions ('simple' config), slop proximity
// emulations, minimum-should-match group filters, and setweight A/B/C/D mappings.
//
// Query-side float boosts are intentionally omitted from tsquery because
// PostgreSQL query weights ('term':A) act as label filters rather than numeric
// boosts; numeric reranking is handled in pure Go by package score.
package pg
