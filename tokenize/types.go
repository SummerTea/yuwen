package tokenize

import (
	"math"
	"strings"
)

// Token represents a segmented token with optional byte offsets, POS tag, and dictionary frequency.
type Token struct {
	Text  string
	Start int    // UTF-8 byte start offset in the input text
	End   int    // UTF-8 byte end offset in the input text
	POS   string // Part-of-speech tag, if present in dictionary
	Freq  int    // Dictionary term frequency, or 0 for out-of-vocabulary terms
}

// WordEntry defines a custom dictionary word for overlay creation or frequency normalization.
type WordEntry struct {
	Word string
	Freq int
	POS  string
}

// Overlay describes incremental dictionary additions and exclusions applied on
// top of a base Segmenter without rebuilding the base double-array trie.
type Overlay struct {
	Add           []WordEntry
	Remove        []string
	NormalizeFreq bool // Linearly scale Add frequencies into [1, 1_000_000]
}

// Config configures a [Segmenter]. All resource paths are explicit; empty
// optional fields disable the corresponding optional component unless auto-discovered
// inside a caller-supplied DictPath directory.
type Config struct {
	DictPath   string  // Required: path to huqie.txt or directory containing rag/huqie.txt (or huqie.txt)
	POSPath    string  // Optional: path to pos-id.def
	CachePath  string  // Optional: path to trie cache file; empty builds purely in memory
	WordNetDir string  // Optional: path to WordNet directory for English lemmatization
	OpenCCDir  string  // Optional: path to OpenCC directory for traditional-to-simplified conversion
	Language   string  // Default stemmer language (defaults to "English")
	PoolSize   int     // Max concurrent analyzer worker handles (defaults to max(2, 2*NumCPU))
	Overlay    Overlay // Optional initial word overlay
}

// Texts extracts the Text field from each Token in order.
func Texts(tokens []Token) []string {
	if len(tokens) == 0 {
		return nil
	}
	out := make([]string, len(tokens))
	for i, tk := range tokens {
		out[i] = tk.Text
	}
	return out
}

// Join joins token texts with single ASCII spaces.
func Join(tokens []Token) string {
	if len(tokens) == 0 {
		return ""
	}
	var b strings.Builder
	for i, tk := range tokens {
		if i > 0 {
			b.WriteByte(' ')
		}
		b.WriteString(tk.Text)
	}
	return b.String()
}

// NormalizeWordFreq returns a copy of entries with Freq linearly scaled into
// [minFreq, maxFreq] (defaulting to [1, 1_000_000] when bounds are non-positive
// or invalid). Relative ordering of frequencies is preserved; if all entries
// share the same frequency, maxFreq is assigned to every entry.
func NormalizeWordFreq(entries []WordEntry, minFreq, maxFreq int) []WordEntry {
	if len(entries) == 0 {
		return nil
	}
	if minFreq <= 0 {
		minFreq = 1
	}
	if maxFreq <= 0 {
		maxFreq = 1_000_000
	}
	if minFreq > maxFreq {
		minFreq, maxFreq = maxFreq, minFreq
	}

	minVal := entries[0].Freq
	maxVal := entries[0].Freq
	for _, e := range entries[1:] {
		if e.Freq < minVal {
			minVal = e.Freq
		}
		if e.Freq > maxVal {
			maxVal = e.Freq
		}
	}

	out := make([]WordEntry, len(entries))
	if maxVal == minVal {
		for i, e := range entries {
			e.Freq = maxFreq
			out[i] = e
		}
		return out
	}

	span := float64(maxVal - minVal)
	targetSpan := float64(maxFreq - minFreq)
	for i, e := range entries {
		scaled := int(math.Floor(float64(e.Freq-minVal)/span*targetSpan)) + minFreq
		if scaled < minFreq {
			scaled = minFreq
		}
		if scaled > maxFreq {
			scaled = maxFreq
		}
		e.Freq = scaled
		out[i] = e
	}
	return out
}
