package count

import (
	"bytes"
	"io"
)

// Source supplies a caller-owned vocabulary or model file as a bounded
// random-access byte source. Constructors validate and read Source eagerly
// during New* and never close or retain Data.
type Source struct {
	Data io.ReaderAt
	Size int64
}

// BytesSource wraps an in-memory byte slice as a Source.
func BytesSource(b []byte) Source {
	return Source{
		Data: bytes.NewReader(b),
		Size: int64(len(b)),
	}
}

// Counter counts tokens for a target tokenizer and trims text to fit a token
// budget. Implementations must be immutable and safe for concurrent use.
type Counter interface {
	Count(text string) int
	TrimToLimit(text string, limit int) string
}

// Encoder extends Counter with exact token ID and piece-text inspection.
type Encoder interface {
	Counter
	Encode(text string) []int32
	Tokens(text string) []string
}
