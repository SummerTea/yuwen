package raganalyzer

import "errors"

// ErrCGORequired is returned when raganalyzer is built with cgo disabled.
var ErrCGORequired = errors.New("yuwen/tokenize: cgo is required for rag_analyzer")

// LoadConfig configures C++ RAGAnalyzer creation and resource loading.
type LoadConfig struct {
	DictFile   string
	POSFile    string
	CacheFile  string
	WordNetDir string
	OpenCCDir  string
}

// WordEntry represents an overlay dictionary entry.
type WordEntry struct {
	Word string
	Freq int
	POS  string
}

// TokenWithPos holds a token text and its UTF-8 byte range in the original input.
type TokenWithPos struct {
	Text  string
	Start int
	End   int
}
