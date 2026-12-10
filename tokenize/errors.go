package tokenize

import (
	"errors"

	"github.com/SummerTea/yuwen/internal/raganalyzer"
)

var (
	// ErrNoDict indicates Config.DictPath was omitted.
	ErrNoDict = errors.New("yuwen/tokenize: no dictionary path provided")

	// ErrBadDict indicates a dictionary, POS file, cache, OpenCC, or WordNet resource could not be loaded.
	ErrBadDict = errors.New("yuwen/tokenize: invalid or malformed dictionary resource")

	// ErrClosed indicates an operation (such as WithOverlay) was attempted on a closed Segmenter.
	ErrClosed = errors.New("yuwen/tokenize: segmenter is closed")

	// ErrCGORequired indicates the binary was built with CGO_ENABLED=0.
	ErrCGORequired = raganalyzer.ErrCGORequired

	// ErrInvalidOverlay indicates an overlay word entry has an empty word, NUL byte, non-positive frequency, or invalid POS tag.
	ErrInvalidOverlay = errors.New("yuwen/tokenize: invalid overlay entry")
)
