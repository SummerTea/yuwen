# Capability inventory

Every capability `yuwen` intends to carry, mapped to its RAGFlow source and to
the package that will own it.

Dependency legend:

| Mark | Meaning |
|---|---|
| `pure` | Go standard library or a small pure-Go dependency |
| `asset` | needs a local resource file (dictionary, vocabulary, WordNet data) |
| `http` | needs an OpenAI-compatible HTTP endpoint |
| `cgo` | needs the C++ analyzer in `internal/binding/cpp` |
| `drop` | not carried over |

Batch legend: `B1` zero-risk, `B2` low-risk, `B3` needs a decision, `B4` needs
an interface, `B5` needs a refactor.

## huqie — segmentation

| Capability | RAGFlow source | Use case | Dep | Batch |
|---|---|---|---|---|
| Maximum forward matching | `rag_analyzer.cpp:1018` | Chinese retrieval segmentation | cgo | B3 |
| Maximum backward matching | `rag_analyzer.cpp:1050` | Disambiguation complement to forward matching | cgo | B3 |
| DFS optimal path + scoring | `rag_analyzer.cpp:1081`, `:996` | Picks the final segmentation among candidates | cgo | B3 |
| Fine-grained re-segmentation | `rag_analyzer.cpp:2482` | Splits long terms to raise recall | cgo | B3 |
| Byte-offset tokenization | `rag_analyzer.cpp:1928` | Highlight positioning, source alignment | cgo | B3 |
| Term frequency lookup | `rag_analyzer.cpp:961` | TF-IDF weighting | cgo | B3 |
| Part-of-speech tagging | `rag_analyzer.cpp:967` | Noun/verb filtering, entity hints | cgo | B3 |
| English NLTK tokenization | `rag_analyzer.cpp:430` | English text handling | pure | B3 |
| Sentence splitting | `rag_analyzer.cpp:686` | Chunking, summarization, question generation | pure | B3 |
| Mixed CJK/Latin splitting | `rag_analyzer.cpp:1527` | Mixed-language documents | pure | B3 |
| Stop-word filtering | `rag_analyzer.cpp:2613` | Noise reduction before retrieval | pure | B3 |
| Analyzer instance copy | `rag_analyzer.cpp:259` | Concurrent requests sharing one dictionary | cgo | B3 |

## normalize — text normalization

| Capability | RAGFlow source | Use case | Dep | Batch |
|---|---|---|---|---|
| Traditional/simplified conversion | `cpp/opencc/` | Traditional query hits simplified documents | asset | B2 |
| Full-width to half-width | `string_utils.h:30` | User input cleanup | pure | B1 |
| Case folding | `string_utils.h:96` | English retrieval normalization | pure | B1 |
| Diacritic folding | `rag_analyzer.cpp:932` | Slovak/Czech retrieval | pure | B2 |
| Snowball stemming (16 languages) | `cpp/stemmer/` | English and European word-form merging | pure | B2 |
| WordNet lemmatization | `wordnet_lemmatizer.cpp:209` | running→run, raises English recall | asset | B2 |
| Charset detection and UTF-8 transcoding | `parser/charset/charset.go:258` | Uploaded file encoding detection | pure | B1 |
| Special-character escaping | `query_builder.go:144` | Query injection safety | pure | B1 |
| CJK/Latin spacing | `query_builder.go:188` | Mixed-language segmentation prep | pure | B1 |
| Interrogative/stop-word removal | `query_builder.go:165` | Question to search terms | pure | B2 |
| Language detection (CJK ratio) | `query_builder.go:128`, `chunk/helpers.go:24` | Routing to the right segmentation strategy | pure | B1 |

## dict — lexical resources

| Capability | RAGFlow source | Use case | Dep | Batch |
|---|---|---|---|---|
| WordNet load + morphy + synsets | `nlp/wordnet.go:108/282/556` | English synonym expansion, lemmatization | asset | B2 |
| Synonym lookup | `nlp/synonym.go:155` | Query expansion | asset | B2 |
| Named-entity type table (235 KB) | `rag/res/ner.json` | Entity typing without a model | asset | B2 |
| Synonym table (268 KB) | `rag/res/synonym.json` | Query expansion | asset | B2 |
| Stop-word list | `nlp/term_weight.go:97` | Weighting noise reduction | pure | B2 |
| Term frequency table | `nlp/term_weight.go:137` | IDF source | asset | B2 |

## chunk — document chunking

| Capability | RAGFlow source | Use case | Dep | Batch |
|---|---|---|---|---|
| Preprocess operator | `parser/chunk/preprocess.go:31` | Newline normalization, blank-line removal, soft-wrap merge | pure | B1 |
| Split · sentence | `parser/chunk/split.go:150` | Sentence-level chunks | pure | B1 |
| Split · char | `parser/chunk/split.go:196` | Character-level chunks (CJK friendly) | pure | B1 |
| Split · paragraph | `parser/chunk/split.go:283` | Paragraph-level chunks | pure | B1 |
| Split · length | `parser/chunk/split.go:236` | Fixed window with overlap | pure | B1 |
| Postprocess · merge | `parser/chunk/postprocess.go:139` | Greedy merge to target size | pure | B1 |
| Postprocess · filter | `parser/chunk/postprocess.go:216` | Minimum length, empty, dedup | pure | B1 |
| Delimiter DSL + regex compilation | `parser/chunk/delim.go:37/85` | Custom chunk delimiters | pure | B1 |
| General chunker | `chunker/general.go:125` | General documents with record boundaries | pure | B5 |
| Token chunker | `chunker/token.go:145` | Token-budgeted chunks with overlap | pure | B5 |
| Title chunker | `chunker/title.go:95` | Heading-hierarchy chunks | pure | B5 |
| Grouped-title chunker | `chunker/group.go:725` | Aggregate to a target heading level | pure | B5 |
| Hierarchy-path chunker | `chunker/hierarchy.go:315` | Chunks carrying ancestor heading chains | pure | B5 |
| QA chunker | `chunker/qa.go:70` | Q/A pair extraction (CSV/TSV/JSON) | pure | B5 |
| Table chunker | `chunker/table.go:85` | HTML table slicing with header repetition | pure | B5 |
| One / Page / Manual chunkers | `chunker/one.go:56`, `page.go:51`, `manual.go:47` | Whole-document, per-page, PDF-coordinate | pure | B5 |
| Adaptive chapter planning | `parser/splitter/plan.go:83` | Long PDF split by outline | asset | B5 |
| Cross-chapter result stitching | `parser/splitter/concat.go:207` | Restore table/paragraph continuity | pure | B5 |
| Markdown block dedup | `knowledge_compiler/common/markdown.go:25` | Fence-aware deduplication | pure | B1 |

## count — token counting and budget control

| Capability | RAGFlow source | Use case | Dep | Batch |
|---|---|---|---|---|
| cl100k_base BPE | `tokenizer/tokenizer.go:738/791/820` | GPT-family token counting and trimming | asset | B3 |
| HuggingFace tokenizer.json BPE | `tokenizer/bpe.go:139/903/911` | Llama/Mistral/Qwen counting | asset | B3 |
| Metaspace BPE | `tokenizer/bpe.go:925` | mmBERT family | asset | B3 |
| SentencePiece Unigram | `tokenizer/spm.go:103/617` | XLM-R / bge-m3 counting | asset | B3 |
| BERT WordPiece | `tokenizer/wordpiece.go:81/386` | bge-large-en counting | asset | B3 |
| Double-array trie | `tokenizer/datrie.go:83` | Fast vocabulary prefix matching | pure | B1 |
| Embedding token limit + calibration | `tokenizer/embedlimit.go:223/424/497` | Prevent context overflow, degrade gracefully | pure | B3 |
| Message fitting | `tokenizer/message_fit.go:51` | Fit multi-turn dialogue into the window | pure | B1 |
| Rune prefix trimming | `tokenizer/trim_limit.go:7` | Generic string truncation | pure | B1 |
| Token usage accounting | `tokenizer/usage.go:44/74` | Billing, quota statistics | pure | B1 |
| Context window trimming (97% budget) | `agent/chat/message_fit.go:121` | Keep the last user turn | pure | B1 |

## weight — term weighting and keyword extraction

| Capability | RAGFlow source | Use case | Dep | Batch |
|---|---|---|---|---|
| TF-IDF weighted by part of speech | `nlp/term_weight.go:329` | Keyword ranking, retrieval scoring | cgo | B2 |
| Short-token phrase merging | `nlp/term_weight.go:208` | 人工 + 智能 → 人工智能 | pure | B2 |
| OOV frequency heuristic | `nlp/term_weight.go:115` | Weight estimation for unknown terms | pure | B2 |
| English compound merging | `nlp/term_weight.go:296` | Keep "New York" intact | pure | B2 |
| Entity type lookup | `nlp/term_weight.go:284` | Person/place/organization detection | asset | B2 |
| Inverted-index tag matching | `component/extractor_tag.go:140` | Automatic document tagging | cgo | B2 |
| Tag source parsing (CSV/XLSX/BIFF8) | `component/tag_source.go:354-574` | Build the tag index from a table | pure | B2 |
| Rule-based language detection | `component/extractor_tag.go:574` | Multilingual tag matching | pure | B2 |

## query — query construction and result scoring

| Capability | RAGFlow source | Use case | Dep | Batch |
|---|---|---|---|---|
| Full-text query construction | `nlp/query_builder.go:249` | Question to search DSL | cgo | B2 |
| Paragraph query construction | `nlp/query_builder.go:632` | Paragraph-level retrieval | pure | B2 |
| Score normalization | `nlp/reranker.go:168` | Align scores across recall paths | pure | B2 |
| Model-free reranking | `nlp/reranker.go:214` | Token-similarity reranking | pure | B2 |
| Hybrid similarity | `nlp/reranker.go:273` | Vector + term fusion | pure | B2 |
| Token similarity | `nlp/reranker.go:314/331/363` | Term-level match scoring | pure | B2 |
| Cosine similarity | `nlp/reranker.go:564` | Vector similarity | pure | B2 |
| Rank-feature scoring | `nlp/reranker.go:595/709` | Business feature weighting | pure | B2 |
| KNN reranking | `nlp/reranker.go:870` | Fuse externally supplied KNN scores | pure | B2 |
| Keyword highlighting | `nlp/retrieval.go:1615-1776` | Highlight matched terms in results | pure | B2 |
| Duplicate ID scoping | `nlp/retrieval.go:809` | Deduplicate across datasets | pure | B2 |
| Query embedding | `nlp/retrieval.go:1146` | Semantic retrieval | http | B4 |
| Model-group failover | `nlp/retrieval_failover.go` | — | drop | — |

## graph — knowledge-graph scoring

| Capability | RAGFlow source | Use case | Dep | Batch |
|---|---|---|---|---|
| N-hop path decomposition + decay | `graph/scoring.go:32` | Multi-hop knowledge-graph retrieval | pure | B2 |
| Double-hit boosting | `graph/scoring.go:55` | Reward keyword ∩ type matches | pure | B2 |
| Relation score fusion | `graph/scoring.go:66` | N-hop + type bonus | pure | B2 |
| Entity/relation ranking | `graph/scoring.go:105/128` | sim × pagerank TopN | pure | B2 |
| Score threshold filtering | `graph/scoring.go:177` | Drop low-quality chunks | pure | B2 |
| CSV serialization + token budget | `graph/scoring.go:165-240` | Inject graph context into prompts | pure | B2 |
| Entity/relation/community chunk parsing | `graph/search.go:218-293` | Deserialize graph index hits | pure | B2 |
| Structure graph build/merge | `structure/graph.go:135` | Entity and relation dedup | pure | B2 |
| Orphan relation filtering | `relations.go:9` | Graph connectivity cleanup | pure | B1 |
| Watershed clustering | `tree/watershed.go:45` | Vector clustering (RAPTOR input) | http | B4 |
| RAPTOR tree construction | `tree/raptor.go:31` | Recursive summary tree for long documents | http | B4 |
| Rule-based relation extraction | `extractor/ner_relation.go:69/218` | Relation extraction without a model | asset | B4 |
| Dependency-rule relation extraction | `extractor/dep_relation.go:284` | Verb lemma + role dictionary | asset | B4 |

## extract — LLM-backed extraction

| Capability | RAGFlow source | Use case | Dep | Batch |
|---|---|---|---|---|
| auto_keywords | `component/extractor.go:951` | Document keyword extraction | http | B4 |
| auto_questions | `component/extractor.go:991` | Generate Q/A pairs to raise recall | http | B4 |
| auto_summary | `component/extractor.go:1039` | Chunk summarization | http | B4 |
| metadata | `component/extractor.go:1252` | Schema-driven metadata extraction | http | B4 |
| tags · LLM branch | `component/extractor_tag.go:429` | Semantic tagging | http | B4 |
| KG query rewrite prompt + JSON parsing | `common/kg_query_rewrite.go:139/148` | Rewrite dialogue into a standalone query | pure | B1 |
| Citation rule generation | `rag/prompts/generator.go:39` | RAG answer citation markup | pure | B1 |
| Prompt template assets | `rag/prompts/*.md` | Reusable prompt library | pure | B1 |
| Dataset navigation summaries | `nlp/datasetnav.go:1710/1637` | Cluster description generation | http | B4 |

## llm — OpenAI-compatible model client

| Capability | RAGFlow source | Use case | Dep | Batch |
|---|---|---|---|---|
| Chat completion (sync) | `models/openai_api_compatible.go:84` | General LLM calls | http | B4 |
| Chat completion (SSE stream) | `models/openai_api_compatible.go:111`, `base_model.go:460` | Streaming output | http | B4 |
| Embeddings | `models/openai.go:160` | Vectorization | http | B4 |
| Rerank | `models/types.go:695` | Precise reranking | http | B4 |
| Provider driver factory (115 cases) | `models/factory.go:33` | Unified multi-vendor access | pure | B4 |
| Provider catalog (111 JSON) | `models/model.go:262` | Model metadata (context length, dimensions) | asset | B4 |
| Token usage parsing | `models/usage_parser.go:24` | Billing | pure | B4 |
| Native tool calls | `models/chat_tools.go:62` | Function calling | http | B4 |
| ASR / TTS / OCR / ParseFile | `models/openai.go:320/471/783/788` | Multimodal input | http | B4 |
| Failover with 30s cooldown | `models/llm.go:146` | High availability | pure | B4 |

## Not carried over

| Capability | RAGFlow source | Reason |
|---|---|---|
| Retrieval main flow | `nlp/retrieval.go:175/838` | Bound to `engine.DocEngine`, `dao`, `permission` |
| Model-group failover | `nlp/retrieval_failover.go` | No NLP logic; pure model-group routing |
| Dataset navigation tree I/O | `nlp/datasetnav.go:228-1930` | Bound to ES/Infinity indexes |
| Context length resolution | `utility/modelcontext/` | Hard dependency on `gorm.DB` and four DAOs |
| OpenAI-compatible server | `handler/agent_openai.go` | Server-side adapter bound to the agent runtime |
| Model-based NER | `extractor/ner.go` | spaCy/thinc local inference + cgo |
| DeepDoc models | `rag/res/deepdoc/` | ONNX local inference |
| ES analyzer pool, PDFium slicing | `tokenizer/tokenizer.go:64`, `splitter/slice.go:27` | cgo-bound |

## Scenario index

| Goal | Capabilities |
|---|---|
| Chinese search engine | huqie segmentation, normalize, query construction, highlighting |
| Document ingestion | charset detection, chunking, token counting, metadata extraction |
| Knowledge graph | relation extraction, structure graph merge, graph scoring |
| Automatic tagging | inverted-index tag matching, tag source parsing |
| Long-document summarization | chapter planning, RAPTOR tree, LLM summary |
| RAG retrieval | query rewrite, hybrid retrieval, reranking, context trimming |
| Multi-vendor model gateway | llm package |
| Token billing and quota | four tokenizers, usage accounting |
| Q/A library construction | QA chunker, auto_questions |
