# Resources

Large resources are never embedded in `yuwen`. This file is the registry: what
each resource is, how it is formatted, how it is supplied, and which tier it
belongs to.

## Tiers

| Tier | Criterion | Handling |
|---|---|---|
| 0 | No resource | Pure algorithm |
| 1 | Under 1 MB, compatible license | `//go:embed` in the consuming package, overridable by caller |
| 2 | Over 1 MB, C++ analyzer tree, or evolving model vocabulary | Caller-supplied only |

## Tier 2 contracts

### Pure-Go reader contract (for pure-Go consumers such as `count` and optional `weight` WordNet)

```go
type Source struct {
    Data io.ReaderAt
    Size int64
}
```

- `io.ReaderAt` + `Size` allows callers to mmap or pass `*bytes.Reader` / `*os.File`.
- Validated at construction time; the library never closes a caller-supplied
  reader and does not retain it past `New`.

### `tokenize` file/directory contract

`tokenize.New(cfg)` takes explicit filesystem paths in `tokenize.Config`
(`DictPath`, and optional `POSPath`, `CachePath`, `WordNetDir`, `OpenCCDir`).
There is no environment-variable lookup and no global path search:

- If `DictPath` is a file path, it is read as the main `huqie.txt` dictionary.
- If `DictPath` is a directory, `tokenize.New` resolves inside that directory
  only:
  - `rag/huqie.txt` (fallback `huqie.txt`) — required
  - `rag/pos-id.def` — optional
  - `wordnet/` — optional (English lemmatization)
  - `opencc/` — optional (OpenCC traditional-to-simplified conversion)
- `CachePath` (optional): when non-empty, caches the compiled double-array trie
  (`darts-clone` binary image) at `CachePath` and, when `POSPath` is omitted,
  writes a paired `<CachePath>.pos` POS table alongside it so cached loads stay
  strictly consistent. When `CachePath` is empty, the trie is built purely in
  memory with no disk writes.

## Registry

| Resource | Consumer | Tier | Format | Typical Size | Notes |
|---|---|---|---|---|---|
| Segmentation dictionary (`huqie.txt`) | `tokenize` | 2 | UTF-8 text lines: `<term><space\|tab><freq><space\|tab><pos>` | ~8.3 MB (~555k entries) | Caller-supplied file; lowercased on ingest into `DartsTrie`. |
| POS tag ID table (`pos-id.def`) | `tokenize` | 2 | UTF-8 text, one POS tag per line (optional) | < 1 KB | If omitted, derived deterministically from `huqie.txt` with index `0` reserved for `""` (max 126 tags so bit 31 stays `0`). |
| Trie binary cache (`huqie.trie` + `.pos`) | `tokenize` | 2 | Little-endian `darts-clone` double-array unit stream (`uint32[]`) + UTF-8 POS list | ~55 MB | Optional cache at caller-chosen `CachePath`. |
| OpenCC conversion config & dicts (`opencc/`) | `tokenize` | 2 | OpenCC `TSCharacters` / `TSPhrases` config & dictionary directory | ~150 KB–2 MB | Optional; when omitted, `tokenize` passes text without OpenCC conversion. |
| WordNet lemmatizer tables (`wordnet/`) | `tokenize` | 2 | WordNet `index.{adj,adv,noun,verb}` and optional `*.exc` | ~15 MB | Optional; when omitted, English tokens still use Snowball stemmer without WordNet lemmatization. |
| Named-entity table (`weight/data/ner.json`) | `weight` | 1 | UTF-8 JSON object `term -> entity_type` | ~230 KB | Embedded default (from RAGFlow `internal/rag/res/ner.json`), overridable/extendable via `weight.Config` and `WithOverlay`. |
| Stopwords table (`weight/data/stopwords.json`) | `weight` | 1 | UTF-8 JSON stopword string array | < 1 KB | 30 RAGFlow default query stopwords embedded, overridable via `weight.Config.StopWords` / `DisableDefaultStop`. |
| Synonym table (`weight/data/synonym.json`) | `weight` | 1 | UTF-8 JSON object `term -> string \| [synonym...]` | ~262 KB | Embedded default (from RAGFlow `internal/rag/res/synonym.json`), overridable via `weight.SynonymConfig` and `WithOverlay`. |
| Chinese surname table | `weight` | 1 | Embedded Go table (single & compound surnames + blacklist/suffix filters) | < 20 KB | Derived from `surname.py`; configurable flag in `weight.Config.EnableSurname`. |
| WordNet synonym database | `weight` | 2 | WordNet 3.0 `index.*` / `data.*` / optional `*.exc` via caller `fs.FS` | ~15 MB | Eagerly parsed at construction; no open file handles retained. |
| Unicode normalization tables (`count/unicode_norm.go`) | `count` | 1 | Embedded Go maps derived from Unicode UCD (`stripAccentsMap`, `nfcPairMap`, `nfkcCompatMap`) | ~60 KB | Pure stdlib `NFC` / `NFKC` / `stripAccents`; overridable via `Normalizer` / `AccentStripper` callbacks. |
| Tiktoken BPE rank table (`*.tiktoken`) | `count` | 2 | UTF-8 text lines: `<base64 token> <rank>` via caller `Source` | 1–3 MB | Supports `cl100k_base`, `o200k_base`, `r50k_base` with optional SHA-1 check. |
| HuggingFace `tokenizer.json` (BPE / Unigram / WordPiece) | `count` | 2 | UTF-8 JSON via caller `Source` | 1–10 MB | Supports Qwen byte-level BPE, Llama/Metaspace BPE, Unigram, and BERT WordPiece. |
| SentencePiece `.model` | `count` | 2 | SentencePiece `ModelProto` binary protobuf via caller `Source` | 1–5 MB | Loaded into compact `internal/trie.DoubleArray` (~4 bytes/slot). |
| BERT WordPiece `vocab.txt` | `count` | 2 | UTF-8 text, one token per line (0-based IDs) via caller `Source` | ~100–300 KB | Configurable `UnkToken`, `ContinuingSubwordPrefix`, and BERT normalizer flags. |

## Obtaining resources

`yuwen` does not embed multi-megabyte dictionaries and never fetches assets over
the network. Callers supply `huqie.txt` (and optional `opencc/`, `wordnet/`,
vocabulary files) directly to constructors.

## Licensing

All bundled or derived code and data licenses are tracked in
[third-party.md](third-party.md).
