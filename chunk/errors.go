package chunk

import "errors"

// ErrInvalidConfig is returned when a chunker configuration is invalid.
var ErrInvalidConfig = errors.New("yuwen/chunk: invalid configuration")
