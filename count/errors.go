package count

import "errors"

var (
	// ErrInvalidConfig is returned when a constructor receives invalid configuration.
	ErrInvalidConfig = errors.New("yuwen/count: invalid configuration")
	// ErrInvalidFormat is returned when a vocabulary or model asset is malformed.
	ErrInvalidFormat = errors.New("yuwen/count: malformed vocabulary or model format")
	// ErrEmptyVocab is returned when a parsed vocabulary contains no tokens.
	ErrEmptyVocab = errors.New("yuwen/count: empty vocabulary")
	// ErrUnsupportedModel is returned when a model type or encoding is unsupported.
	ErrUnsupportedModel = errors.New("yuwen/count: unsupported model type")
	// ErrMissingUnkToken is returned when a WordPiece vocabulary lacks its unk token.
	ErrMissingUnkToken = errors.New("yuwen/count: missing unknown token in vocabulary")
)
