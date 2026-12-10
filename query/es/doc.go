// Package es translates engine-agnostic query.Plan values into
// Elasticsearch / OpenSearch Lucene query_string expressions and field boosts.
//
// It produces strings and structured metadata only and never embeds HTTP or
// Elasticsearch client dependencies.
package es
