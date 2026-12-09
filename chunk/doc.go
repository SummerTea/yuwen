// Package chunk splits documents into retrievable units.
//
// It provides the preprocess/split/postprocess operator pipeline plus the
// document-level chunkers: general, token-budgeted, title-hierarchy,
// grouped-title, hierarchy-path, QA, table, page, and manual.
//
// Derived from RAGFlow internal/parser/chunk and
// internal/ingestion/component/chunker.
package chunk
