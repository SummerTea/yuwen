package weight

import "errors"

var (
	// ErrNilTokenizer is returned by NewCalculator when Config.Tokenizer is nil.
	ErrNilTokenizer = errors.New("yuwen/weight: tokenizer is nil")
	// ErrBadData is returned when embedded or custom lexical data cannot be decoded.
	ErrBadData = errors.New("yuwen/weight: invalid dictionary data")
	// ErrBadWordNet is returned when a caller-supplied WordNet fs.FS is invalid or incomplete.
	ErrBadWordNet = errors.New("yuwen/weight: invalid wordnet data")
)
