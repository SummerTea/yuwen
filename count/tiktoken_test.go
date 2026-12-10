package count

import (
	"crypto/sha1"
	"encoding/base64"
	"encoding/hex"
	"errors"
	"fmt"
	"reflect"
	"strings"
	"sync"
	"testing"

	"github.com/SummerTea/yuwen/internal/asset"
)

func buildSyntheticTiktokenBytes() []byte {
	var b strings.Builder
	rank := 0
	for c := byte(0); ; c++ {
		b.WriteString(base64.StdEncoding.EncodeToString([]byte{c}))
		b.WriteByte(' ')
		b.WriteString(fmt.Sprintf("%d\n", rank))
		rank++
		if c == 255 {
			break
		}
	}
	for _, tok := range []string{
		"he", "ll", "lo", "hel", "llo", "hello",
		" wo", "wor", "rld", " world",
		"'s", "  ", "\n\n", "  \n",
		"aa", "aaaa", "aaaaaaaa",
	} {
		b.WriteString(base64.StdEncoding.EncodeToString([]byte(tok)))
		b.WriteByte(' ')
		b.WriteString(fmt.Sprintf("%d\n", rank))
		rank++
	}
	return []byte(b.String())
}

func TestNewTiktokenValidationAndEncodeDecode(t *testing.T) {
	payload := buildSyntheticTiktokenBytes()
	sum := sha1.Sum(payload)
	hexSum := hex.EncodeToString(sum[:])

	if _, err := NewTiktoken(TiktokenConfig{Source: BytesSource(payload), Encoding: "bad"}); !errors.Is(err, ErrUnsupportedModel) {
		t.Fatalf("bad encoding got %v, want %v", err, ErrUnsupportedModel)
	}
	if _, err := NewTiktoken(TiktokenConfig{Source: BytesSource([]byte("bad line"))}); !errors.Is(err, ErrInvalidFormat) {
		t.Fatalf("bad format got %v, want %v", err, ErrInvalidFormat)
	}
	if _, err := NewTiktoken(TiktokenConfig{Source: BytesSource([]byte("\n\n"))}); !errors.Is(err, ErrEmptyVocab) {
		t.Fatalf("empty vocab got %v, want %v", err, ErrEmptyVocab)
	}
	if _, err := NewTiktoken(TiktokenConfig{Source: BytesSource(payload), ExpectedSHA1: "0000"}); !errors.Is(err, asset.ErrDigestMismatch) {
		t.Fatalf("sha1 mismatch got %v, want %v", err, asset.ErrDigestMismatch)
	}

	tk, err := NewTiktoken(TiktokenConfig{
		Source:       BytesSource(payload),
		Encoding:     TiktokenCL100K,
		ExpectedSHA1: hexSum,
	})
	if err != nil {
		t.Fatalf("NewTiktoken: %v", err)
	}

	text := "hello world's\n\n" + strings.Repeat("a", 80) + " 中文"
	ids := tk.Encode(text)
	if got := tk.Count(text); got != len(ids) {
		t.Fatalf("Count=%d != len(Encode)=%d", got, len(ids))
	}
	if decoded := tk.Decode(ids); decoded != text {
		t.Fatalf("Decode roundtrip = %q, want %q", decoded, text)
	}
	if toks := tk.Tokens(text); len(toks) != len(ids) || strings.Join(toks, "") != text {
		t.Fatalf("Tokens mismatch: %v", toks)
	}
	if tk.Count("") != 0 || tk.Encode("") != nil || tk.Tokens("") != nil {
		t.Fatal("empty input must return 0 / nil")
	}

	trimmed := tk.TrimToLimit("hello world hello world", 2)
	if tk.Count(trimmed) > 2 {
		t.Fatalf("TrimToLimit exceeded limit: %q (%d)", trimmed, tk.Count(trimmed))
	}

	// Concurrent safety under -race.
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 100; i++ {
				_ = tk.Count(text)
				_ = tk.Encode("hello world")
				_ = tk.Tokens("hello world")
			}
		}()
	}
	wg.Wait()
}

func TestPretokenizeCL100KO200KR50KParity(t *testing.T) {
	clCases := []struct {
		in   string
		want []string
	}{
		{"", nil},
		{"  \n  ", []string{"  \n  "}},
		{"  \t  ", []string{"  \t  "}},
		{"a  \n  ", []string{"a", "  \n  "}},
		{"a\n\nb", []string{"a", "\n\n", "b"}},
		{"a  \n  b", []string{"a", "  \n", " ", " b"}},
		{"a\t\n b", []string{"a", "\t\n", " b"}},
		{"foo! \nbar", []string{"foo", "!", " \n", "bar"}},
		{"foo!\n\nbar", []string{"foo", "!\n\n", "bar"}},
		{"foo!/bar", []string{"foo", "!/", "bar"}},
		{"a 's", []string{"a", " '", "s"}},
		{"don't STOP'S", []string{"don", "'t", " STOP", "'S"}},
		{"   leading   trailing   ", []string{"  ", " leading", "  ", " trailing", "   "}},
		{"中A", []string{"中A"}},
		{"HTTPServer", []string{"HTTPServer"}},
		{"iPhone15ProMax", []string{"iPhone", "15", "ProMax"}},
		{"1234567", []string{"123", "456", "7"}},
	}
	for _, tc := range clCases {
		got := pretokenizeCL100K(tc.in)
		if !reflect.DeepEqual(got, tc.want) {
			t.Errorf("cl100k(%q) = %#v, want %#v", tc.in, got, tc.want)
		}
	}

	o2Cases := []struct {
		in   string
		want []string
	}{
		{"", nil},
		{"a\n\nb", []string{"a", "\n\n", "b"}},
		{"a  \n  b", []string{"a", "  \n", " ", " b"}},
		{"foo!/bar", []string{"foo", "!/", "bar"}},
		{"don't STOP'S", []string{"don't", " STOP'S"}},
		{"   leading   trailing   ", []string{"  ", " leading", "  ", " trailing", "   "}},
		{"中A", []string{"中", "A"}},
		{"HTTPServer", []string{"HTTPServer"}},
		{"iPhone15ProMax", []string{"i", "Phone", "15", "Pro", "Max"}},
		{"a 's", []string{"a", " '", "s"}},
		{"!hello", []string{"!hello"}},
	}
	for _, tc := range o2Cases {
		got := pretokenizeO200K(tc.in)
		if !reflect.DeepEqual(got, tc.want) {
			t.Errorf("o200k(%q) = %#v, want %#v", tc.in, got, tc.want)
		}
	}

	r50Cases := []struct {
		in   string
		want []string
	}{
		{"", nil},
		{"a\n\nb", []string{"a", "\n", "\n", "b"}},
		{"a  \n  b", []string{"a", "  \n ", " b"}},
		{"don't STOP'S", []string{"don", "'t", " STOP", "'", "S"}},
		{"   leading   trailing   ", []string{"  ", " leading", "  ", " trailing", "   "}},
		{"iPhone15ProMax", []string{"iPhone", "15", "ProMax"}},
	}
	for _, tc := range r50Cases {
		got := pretokenizeR50K(tc.in)
		if !reflect.DeepEqual(got, tc.want) {
			t.Errorf("r50k(%q) = %#v, want %#v", tc.in, got, tc.want)
		}
	}
}
