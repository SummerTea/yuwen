// Package yuwen is a Go toolkit for Chinese-first text processing.
//
// The toolkit covers the text pipeline a retrieval system needs: segmentation,
// normalization, lexical resources, chunking, token counting, term weighting,
// query construction, result scoring, graph scoring, and LLM-backed
// extraction. Everything runs on CPU; model access goes through
// OpenAI-compatible HTTP endpoints in package llm.
//
// # Packages
//
//	huqie      Chinese word segmentation
//	normalize  text normalization, stemming, lemmatization
//	dict       lexical resources
//	chunk      document chunking
//	count      token counting and budget control
//	weight     term weighting and keyword extraction
//	query      query construction and result scoring
//	graph      knowledge-graph scoring
//	extract    LLM-backed extraction
//	llm        OpenAI-compatible model client
//
// # Attribution
//
// yuwen is derived from RAGFlow (https://github.com/infiniflow/ragflow),
// Copyright 2026 The InfiniFlow Authors, licensed under the Apache License 2.0.
// See NOTICE for details.
package yuwen
