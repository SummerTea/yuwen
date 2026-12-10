package count

import (
	"errors"
	"reflect"
	"strings"
	"sync"
	"testing"
)

func TestWordPieceVocabAndJSON(t *testing.T) {
	vocabLines := []string{
		"[PAD]", "[UNK]", "[CLS]", "[SEP]",
		"hello", "world", "cafe", "ab", "中", "文",
		"play", "##ing", "rocket", "🚀🔥",
		",", "!", "?",
	}
	vocabTxt := strings.Join(vocabLines, "\n") + "\n"

	wp, err := NewWordPiece(WordPieceConfig{Source: BytesSource([]byte(vocabTxt))})
	if err != nil {
		t.Fatalf("NewWordPiece(vocab.txt): %v", err)
	}

	// Control / Cf chars deleted: "a\u200bb" -> "ab"; zero-padded CJK; accents stripped (both NFC and NFD); lowercase.
	if got := wp.Tokens("Hello, a\u200bb Café café\u0301 中文 playing!"); !reflect.DeepEqual(got, []string{"hello", ",", "ab", "cafe", "cafe", "中", "文", "play", "##ing", "!"}) {
		t.Fatalf("Tokens = %v", got)
	}
	if got := wp.Count("Hello, a\u200bb Café 中文 playing!"); got != 9 {
		t.Fatalf("Count = %d, want 9", got)
	}

	// Emoji category S is NOT split as punctuation (stays one word; if OOV, collapses to single [UNK], if in vocab matches whole word).
	if got := wp.Tokens("🚀🔥"); !reflect.DeepEqual(got, []string{"🚀🔥"}) {
		t.Fatalf("emoji token = %v", got)
	}
	if got := wp.Tokens("playzzz"); !reflect.DeepEqual(got, []string{"[UNK]"}) {
		t.Fatalf("partial match bad word must collapse to single [UNK], got %v", got)
	}

	// Exceeding MaxCharsPerWord collapses to [UNK].
	longWord := strings.Repeat("a", 101)
	if got := wp.Tokens(longWord); !reflect.DeepEqual(got, []string{"[UNK]"}) {
		t.Fatalf("overlength word = %v, want [[UNK]]", got)
	}

	if tr := wp.TrimToLimit("hello world 中文", 2); tr != "hello world " {
		t.Fatalf("TrimToLimit = %q, want %q", tr, "hello world ")
	}

	// tokenizer.json WordPiece with lowercase=false (cased Chinese BERT style)
	jsonDoc := `{
	  "normalizer": {"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": null, "lowercase": false},
	  "model": {
	    "type": "WordPiece",
	    "unk_token": "[UNK]",
	    "continuing_subword_prefix": "##",
	    "max_input_chars_per_word": 50,
	    "vocab": {"[UNK]": 0, "Hello": 1, "中": 2, "文": 3}
	  }
	}`
	casedWP, err := NewWordPiece(WordPieceConfig{Source: BytesSource([]byte(jsonDoc))})
	if err != nil {
		t.Fatalf("NewWordPiece(json): %v", err)
	}
	if got := casedWP.Tokens("Hello中文"); !reflect.DeepEqual(got, []string{"Hello", "中", "文"}) {
		t.Fatalf("cased json Tokens = %v", got)
	}
	if got := casedWP.Tokens("hello"); !reflect.DeepEqual(got, []string{"[UNK]"}) {
		t.Fatalf("cased json lowercase should be [UNK], got %v", got)
	}

	// Missing [UNK] error
	if _, err := NewWordPiece(WordPieceConfig{Source: BytesSource([]byte("hello\nworld\n"))}); !errors.Is(err, ErrMissingUnkToken) {
		t.Fatalf("missing unk got %v, want %v", err, ErrMissingUnkToken)
	}

	// Concurrency
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 100; i++ {
				_ = wp.Count("Hello, a\u200bb Café 中文 playing!")
				_ = wp.Encode("Hello 中文")
			}
		}()
	}
	wg.Wait()
}
