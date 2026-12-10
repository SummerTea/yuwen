// Package normalize provides stateless pure-Go text normalization, language
// detection, and query question-word stripping.
//
// All functions in this package are pure CPU transforms using only the Go
// standard library. TradToSimp uses an embedded common-character table for
// single-character Traditional-to-Simplified Chinese normalization; callers
// requiring full OpenCC phrase-level conversion can supply an OpenCC dictionary
// directory to tokenize.Config or use TradToSimpWithMap.
package normalize
