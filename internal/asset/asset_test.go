package asset

import (
	"bytes"
	"crypto/sha1"
	"encoding/hex"
	"errors"
	"io"
	"os"
	"path/filepath"
	"testing"
)

func TestReadAllValidationAndSuccess(t *testing.T) {
	if _, err := ReadAll(nil, 10, 0); !errors.Is(err, ErrNilReader) {
		t.Fatalf("nil reader got %v, want %v", err, ErrNilReader)
	}
	r := bytes.NewReader([]byte("abcdef"))
	if _, err := ReadAll(r, 0, 0); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("zero size got %v, want %v", err, ErrInvalidSize)
	}
	if _, err := ReadAll(r, -5, 0); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("negative size got %v, want %v", err, ErrInvalidSize)
	}
	if _, err := ReadAll(r, 6, 4); !errors.Is(err, ErrSizeTooLarge) {
		t.Fatalf("too large got %v, want %v", err, ErrSizeTooLarge)
	}
	if _, err := ReadAll(r, 10, 100); !errors.Is(err, ErrShortRead) {
		t.Fatalf("short read got %v, want %v", err, ErrShortRead)
	}

	got, err := ReadAll(r, 6, 0)
	if err != nil {
		t.Fatalf("ReadAll bytes.Reader: %v", err)
	}
	if string(got) != "abcdef" {
		t.Fatalf("got %q, want %q", got, "abcdef")
	}
}

func TestReadAllFileLeavesOpenAndSeekUntouched(t *testing.T) {
	path := filepath.Join(t.TempDir(), "sample.bin")
	payload := []byte("0123456789abcdef")
	if err := os.WriteFile(path, payload, 0o600); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()

	// Move file seek offset to verify ReadAll via ReaderAt does not disturb it.
	if _, err := f.Seek(5, io.SeekStart); err != nil {
		t.Fatal(err)
	}
	got, err := ReadAll(f, int64(len(payload)), 0)
	if err != nil {
		t.Fatalf("ReadAll file: %v", err)
	}
	if !bytes.Equal(got, payload) {
		t.Fatalf("got %q, want %q", got, payload)
	}
	off, err := f.Seek(0, io.SeekCurrent)
	if err != nil {
		t.Fatalf("file was closed or seek failed: %v", err)
	}
	if off != 5 {
		t.Fatalf("seek offset changed to %d, want 5", off)
	}
}

func TestVerifySHA1Hex(t *testing.T) {
	data := []byte("hello yuwen")
	sum := sha1.Sum(data)
	hexLower := hex.EncodeToString(sum[:])
	hexUpper := string(bytes.ToUpper([]byte(hexLower)))

	if err := VerifySHA1Hex(data, ""); err != nil {
		t.Fatalf("empty expected hex should succeed: %v", err)
	}
	if err := VerifySHA1Hex(data, "   "); err != nil {
		t.Fatalf("blank expected hex should succeed: %v", err)
	}
	if err := VerifySHA1Hex(data, hexLower); err != nil {
		t.Fatalf("lowercase sha1 failed: %v", err)
	}
	if err := VerifySHA1Hex(data, "  "+hexUpper+"\n"); err != nil {
		t.Fatalf("uppercase sha1 failed: %v", err)
	}
	if err := VerifySHA1Hex(data, "0000000000000000000000000000000000000000"); !errors.Is(err, ErrDigestMismatch) {
		t.Fatalf("wrong sha1 got %v, want %v", err, ErrDigestMismatch)
	}
}
