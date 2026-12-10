// Package query builds engine-agnostic weighted retrieval query plans from raw
// user queries or paragraphs.
//
// Plans produced by Planner contain clean, unescaped terms and structural
// expansion metadata (weights, synonyms, fine-grained decompositions,
// proximity constraints, and minimum-should-match ratios). Dialect-specific
// escaping and syntax live exclusively in query/es, query/pg, and query/fts5.
package query
