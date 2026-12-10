package count

import (
	"encoding/json"
	"errors"
	"reflect"
	"sync"
	"testing"
)

// Ported from RAGFlow internal/tokenizer/bpe_merge_test.go & bpe_metaspace_test.go.

func TestBPEMergeDeferredAndCheapestFirst(t *testing.T) {
	m1 := &BPE{merges: map[string]int{"a b": 5, "ab c": 0}}
	if got := m1.merge([]string{"a", "b", "c"}); !reflect.DeepEqual(got, []string{"abc"}) {
		t.Fatalf("deferred merge dropped: got %v, want [abc]", got)
	}
	m2 := &BPE{merges: map[string]int{"a b": 0, "ab c": 1}}
	if got := m2.merge([]string{"a", "b", "c"}); !reflect.DeepEqual(got, []string{"abc"}) {
		t.Fatalf("cheapest merge mismatch: got %v, want [abc]", got)
	}
}

func TestPretokenizeMetaspaceUnits(t *testing.T) {
	cases := []struct {
		text string
		want []string
	}{
		{"a b", []string{"▁a", "▁b"}},
		{"a\nb", []string{"▁a", "\n", "▁b"}},
		{"a  b", []string{"▁a", "▁", "▁b"}},
		{" a", []string{"▁a"}},
		{"a ", []string{"▁a", "▁"}},
		{"   leading", []string{"▁", "▁", "▁leading"}},
		{"a\tb", []string{"▁a\tb"}},
		{"a\rb", []string{"▁a\rb"}},
		{"a\n\nb", []string{"▁a", "\n\n", "▁b"}},
		{"a\n", []string{"▁a", "\n"}},
		{"\na", []string{"\n", "▁a"}},
		{"日\n本", []string{"▁日", "\n", "▁本"}},
		{"hello, world!", []string{"▁hello,", "▁world!"}},
		{"", nil},
	}
	m := &BPE{flavor: BPEFlavorMetaspace}
	for _, c := range cases {
		got := pretokenizeMetaspace(m.normalize(c.text))
		if !reflect.DeepEqual(got, c.want) {
			t.Errorf("pretokenizeMetaspace(%q) = %q, want %q", c.text, got, c.want)
		}
	}
}

const metaspaceBPEFixture = `{
  "model": {
    "type": "BPE",
    "unk_token": "<unk>",
    "byte_fallback": true,
    "vocab": {
      "<unk>": 1, "▁": 100, "a": 101, "b": 102, "\n": 103,
      "▁a": 104, "▁b": 105, "\n\n": 107, "\t": 108, "\r": 109,
      "x": 110, "▁x": 111, "日": 112, "本": 113, "▁日": 114, "▁本": 115,
      "<0x41>": 116
    },
    "merges": ["▁ a", "▁ b", "▁ x", "▁ 日", "▁ 本", "\n \n"]
  }
}`

func TestBPEMetaspaceQwenLlamaAndErrors(t *testing.T) {
	enc, err := NewBPE(BPEConfig{Source: BytesSource([]byte(metaspaceBPEFixture)), Flavor: BPEFlavorMetaspace})
	if err != nil {
		t.Fatalf("NewBPE metaspace: %v", err)
	}
	cases := []struct {
		text string
		want []int32
	}{
		{"a b", []int32{104, 105}},
		{"a\nb", []int32{104, 103, 105}},
		{"a  b", []int32{104, 100, 105}},
		{" a", []int32{104}},
		{"a ", []int32{104, 100}},
		{"a\tb", []int32{104, 108, 102}},
		{"a\rb", []int32{104, 109, 102}},
		{"a\n\nb", []int32{104, 107, 105}},
		{"\na", []int32{103, 104}},
		{"日\n本", []int32{114, 103, 115}},
		{"x", []int32{111}},
		{"A", []int32{100, 116}},
		{"", nil},
	}
	for _, c := range cases {
		got := enc.Encode(c.text)
		if !reflect.DeepEqual(got, c.want) {
			t.Errorf("Encode(%q) = %v, want %v", c.text, got, c.want)
		}
		if n := enc.Count(c.text); n != len(c.want) {
			t.Errorf("Count(%q) = %d, want %d", c.text, n, len(c.want))
		}
	}

	// Qwen NFC + array-of-pairs merges + Tokens + TrimToLimit
	qwenFixture := `{
	  "model": {
	    "type": "BPE",
	    "vocab": {
	      "h": 0, "i": 1, "hi": 2, "Ġ": 3, "Ġhi": 4,
	      "c": 5, "a": 6, "f": 7, "ca": 8, "caf": 9,
	      "Ã": 10, "©": 11, "Ã©": 12, "cafÃ©": 13, "ĠcafÃ©": 14
	    },
	    "merges": [["h", "i"], ["c", "a"], ["ca", "f"], ["Ã", "©"], ["caf", "Ã©"], ["Ġ", "cafÃ©"]]
	  }
	}`
	qwen, err := NewBPE(BPEConfig{Source: BytesSource([]byte(qwenFixture)), Flavor: BPEFlavorQwen})
	if err != nil {
		t.Fatalf("NewBPE qwen: %v", err)
	}
	// Decomposed "cafe\u0301" normalizes via NFC to "café", whose UTF-8 bytes map via GPT-2 byte-level to "cafÃ©".
	if got := qwen.Tokens("hi cafe\u0301"); !reflect.DeepEqual(got, []string{"hi", "ĠcafÃ©"}) {
		t.Fatalf("unexpected qwen tokens: %v", got)
	}
	if qwen.Count("hi cafe\u0301") != 2 {
		t.Fatalf("qwen count = %d, want 2", qwen.Count("hi cafe\u0301"))
	}
	if tr := qwen.TrimToLimit("hi cafe\u0301", 1); tr != "hi" {
		t.Fatalf("qwen TrimToLimit = %q, want hi", tr)
	}

	// Llama flavor
	llama, err := NewBPE(BPEConfig{Source: BytesSource([]byte(metaspaceBPEFixture)), Flavor: BPEFlavorLlama})
	if err != nil {
		t.Fatalf("NewBPE llama: %v", err)
	}
	if got := llama.Encode("a b"); !reflect.DeepEqual(got, []int32{104, 105}) {
		t.Fatalf("llama Encode(\"a b\") = %v", got)
	}

	// Rejection of non-BPE model
	nonBPE, _ := json.Marshal(map[string]any{"model": map[string]any{"type": "WordPiece", "vocab": map[string]int32{"[PAD]": 0}}})
	if _, err := NewBPE(BPEConfig{Source: BytesSource(nonBPE), Flavor: BPEFlavorQwen}); !errors.Is(err, ErrUnsupportedModel) {
		t.Fatalf("non-BPE got %v, want %v", err, ErrUnsupportedModel)
	}

	// Concurrency
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 100; i++ {
				_ = enc.Count("a b 日\n本 A")
				_ = qwen.Count("hi cafe\u0301")
			}
		}()
	}
	wg.Wait()
}
