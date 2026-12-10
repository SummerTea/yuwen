package chunk

import (
	"unicode/utf8"

	"github.com/SummerTea/yuwen/normalize"
)

// Counter measures the size of text (in tokens, runes, or bytes) for chunking
// budget decisions. Any *count.Counter satisfies this interface directly.
type Counter interface {
	Count(text string) int
}

// CounterFunc adapts a function to the Counter interface.
type CounterFunc func(text string) int

// Count implements Counter.
func (f CounterFunc) Count(text string) int {
	if f == nil {
		return utf8.RuneCountInString(text)
	}
	return f(text)
}

// RuneCounter counts Unicode runes via utf8.RuneCountInString.
type RuneCounter struct{}

// Count returns the number of Unicode runes in text.
func (RuneCounter) Count(text string) int {
	return utf8.RuneCountInString(text)
}

// Chunk represents a single emitted text segment with size, optional UTF-8 byte
// offsets into the source text, structural header breadcrumbs, and detected language.
//
// Start and End are -1 when the chunk text was transformed (e.g., table-to-KV
// rewriting or merged non-contiguous spans) and does not correspond to a single
// contiguous slice of the original input.
type Chunk struct {
	Index    int
	Text     string
	Size     int
	Start    int
	End      int
	Headers  []string
	Language normalize.Lang
}

// Chunker splits an input document into chunks. Implementations are immutable
// after construction and safe for concurrent use.
type Chunker interface {
	Chunk(text string) []Chunk
}

func effectiveCounter(c Counter) Counter {
	if c == nil {
		return RuneCounter{}
	}
	return c
}

func cloneHeaders(h []string) []string {
	if len(h) == 0 {
		return nil
	}
	out := make([]string, len(h))
	copy(out, h)
	return out
}

func makeChunk(idx int, text string, start, end int, headers []string, c Counter) Chunk {
	return Chunk{
		Index:    idx,
		Text:     text,
		Size:     c.Count(text),
		Start:    start,
		End:      end,
		Headers:  cloneHeaders(headers),
		Language: normalize.DetectLanguage(text),
	}
}
