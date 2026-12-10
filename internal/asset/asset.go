// Package asset provides bounded, validated reading and optional SHA-1 digest
// verification for caller-supplied io.ReaderAt resources.
//
// Constructors use these helpers to read vocabulary and model files without
// retaining or closing caller-supplied readers.
package asset

import (
	"crypto/sha1"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"strings"
)

// DefaultMaxBytes caps an unbounded asset read at 128 MiB.
const DefaultMaxBytes int64 = 128 << 20

var (
	// ErrNilReader is returned when the caller supplies a nil io.ReaderAt.
	ErrNilReader = errors.New("yuwen/asset: reader is nil")
	// ErrInvalidSize is returned when the declared asset size is <= 0.
	ErrInvalidSize = errors.New("yuwen/asset: size must be positive")
	// ErrSizeTooLarge is returned when the declared size exceeds maxBytes.
	ErrSizeTooLarge = errors.New("yuwen/asset: size exceeds maximum limit")
	// ErrShortRead is returned when fewer than size bytes can be read.
	ErrShortRead = errors.New("yuwen/asset: unexpected EOF while reading source")
	// ErrDigestMismatch is returned when SHA-1 verification fails.
	ErrDigestMismatch = errors.New("yuwen/asset: sha1 digest mismatch")
)

// ReadAll reads exactly size bytes from r starting at offset 0. If maxBytes <= 0,
// DefaultMaxBytes is used. ReadAll never closes r and never retains it.
func ReadAll(r io.ReaderAt, size int64, maxBytes int64) ([]byte, error) {
	if r == nil {
		return nil, ErrNilReader
	}
	if size <= 0 {
		return nil, ErrInvalidSize
	}
	if maxBytes <= 0 {
		maxBytes = DefaultMaxBytes
	}
	if size > maxBytes {
		return nil, fmt.Errorf("%w: size %d > limit %d", ErrSizeTooLarge, size, maxBytes)
	}
	buf := make([]byte, size)
	sr := io.NewSectionReader(r, 0, size)
	if _, err := io.ReadFull(sr, buf); err != nil {
		if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
			return nil, fmt.Errorf("%w: %v", ErrShortRead, err)
		}
		return nil, fmt.Errorf("yuwen/asset: reading source: %w", err)
	}
	return buf, nil
}

// VerifySHA1Hex checks data against expectedHex (case-insensitive). If
// expectedHex is empty or whitespace-only, VerifySHA1Hex returns nil.
func VerifySHA1Hex(data []byte, expectedHex string) error {
	want := strings.TrimSpace(expectedHex)
	if want == "" {
		return nil
	}
	sum := sha1.Sum(data)
	got := hex.EncodeToString(sum[:])
	if !strings.EqualFold(got, want) {
		return fmt.Errorf("%w: got %s, want %s", ErrDigestMismatch, got, strings.ToLower(want))
	}
	return nil
}
