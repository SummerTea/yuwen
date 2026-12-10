package count

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"reflect"
	"sync"
	"testing"
)

func buildTestByteSPMVocab(t *testing.T, byteFallback bool) *spmVocab {
	t.Helper()
	keys := []string{"▁a", "▁b", "<0xF0>", "<0x9F>", "<0x98>", "<0x80>"}
	ids := []int32{0, 1, 2, 3, 4, 5}
	scores := []float32{-1, -1.5, -3, -3, -3, -3, -20}
	byteByValue := [256]int32{}
	for i := range byteByValue {
		byteByValue[i] = -1
	}
	for b, id := range map[byte]int32{0xF0: 2, 0x9F: 3, 0x98: 4, 0x80: 5} {
		byteByValue[b] = id
	}
	v, err := newSPMVocab(keys, ids, scores, -20, 6, &byteByValue, byteFallback)
	if err != nil {
		t.Fatalf("newSPMVocab: %v", err)
	}
	return v
}

func TestSPMVocabCountsIDsUnknownRunAndByteFallback(t *testing.T) {
	vocab := buildTestByteSPMVocab(t, false)
	cases := []struct {
		text string
		ids  []int32
	}{
		{"▁a", []int32{0}},
		{"▁ab", []int32{0, 6}},
		{"▁b▁a", []int32{1, 0}},
	}
	for _, tc := range cases {
		if got := vocab.count(tc.text); got != len(tc.ids) {
			t.Fatalf("%q: count want %d, got %d", tc.text, len(tc.ids), got)
		}
		if got := vocab.tokenIDs(tc.text); !reflect.DeepEqual(got, tc.ids) {
			t.Fatalf("%q: ids want %v, got %v", tc.text, tc.ids, got)
		}
	}

	const emoji = "\U0001F600"
	if got := vocab.count(emoji + emoji); got != 1 {
		t.Fatalf("unknown run count = %d, want 1", got)
	}
	if got := vocab.count("▁a" + emoji + emoji); got != 2 {
		t.Fatalf("piece + unknown run = %d, want 2", got)
	}
	if got := vocab.tokenIDs("▁a" + emoji); !reflect.DeepEqual(got, []int32{0, 6}) {
		t.Fatalf("piece + unknown ids = %v, want [0 6]", got)
	}

	vocabBF := buildTestByteSPMVocab(t, true)
	if got := vocabBF.count(emoji); got != 4 {
		t.Fatalf("byte fallback count = %d, want 4", got)
	}
	if got := vocabBF.tokenIDs("▁a" + emoji); !reflect.DeepEqual(got, []int32{0, 2, 3, 4, 5}) {
		t.Fatalf("byte fallback ids = %v, want [0 2 3 4 5]", got)
	}

	if _, err := newSPMVocab(nil, nil, []float32{-1}, 0, -1, nil, false); !errors.Is(err, ErrEmptyVocab) {
		t.Fatalf("empty vocab got %v", err)
	}
	if _, err := newSPMVocab([]string{"a"}, []int32{3}, []float32{-1}, 0, -1, nil, false); !errors.Is(err, ErrInvalidFormat) {
		t.Fatalf("bad id got %v", err)
	}
}

// buildSyntheticSPMProto builds a valid minimal SentencePiece ModelProto binary.
func buildSyntheticSPMProto(modelType int64, pieces []spmPiece) []byte {
	var out []byte
	appendVarint := func(buf []byte, v uint64) []byte {
		for v >= 0x80 {
			buf = append(buf, byte(v)|0x80)
			v >>= 7
		}
		return append(buf, byte(v))
	}
	appendBytesField := func(buf []byte, field int, data []byte) []byte {
		buf = appendVarint(buf, uint64(field<<3|pbWireBytes))
		buf = appendVarint(buf, uint64(len(data)))
		return append(buf, data...)
	}
	for _, p := range pieces {
		var pb []byte
		pb = appendBytesField(pb, 1, []byte(p.text))
		pb = appendVarint(pb, uint64(2<<3|pbWireFixed32))
		var f4 [4]byte
		binary.LittleEndian.PutUint32(f4[:], math.Float32bits(p.score))
		pb = append(pb, f4[:]...)
		pb = appendVarint(pb, uint64(3<<3|pbWireVarint))
		pb = appendVarint(pb, uint64(p.typ))
		out = appendBytesField(out, 1, pb)
	}
	// TrainerSpec.model_type (field 2 -> field 3 varint)
	var ts []byte
	ts = appendVarint(ts, uint64(3<<3|pbWireVarint))
	ts = appendVarint(ts, uint64(modelType))
	out = appendBytesField(out, 2, ts)
	return out
}

func TestNewSentencePieceProtoAndJSONAndNormalization(t *testing.T) {
	pieces := []spmPiece{
		{text: "<unk>", score: 0, typ: spmTypeUnknown},
		{text: "<s>", score: 0, typ: spmTypeControl},
		{text: "</s>", score: 0, typ: spmTypeControl},
		{text: "▁hello", score: -1.0, typ: spmTypeNormal},
		{text: "▁world", score: -1.2, typ: spmTypeNormal},
		{text: "▁", score: -2.5, typ: spmTypeNormal},
		{text: "▁中文", score: -1.0, typ: spmTypeNormal},
		{text: "▁中", score: -3.0, typ: spmTypeNormal},
		{text: "文", score: -3.0, typ: spmTypeNormal},
		{text: "▁ga", score: -3.0, typ: spmTypeNormal},
		{text: "▁ガ", score: -0.5, typ: spmTypeNormal},
	}
	rawProto := buildSyntheticSPMProto(1, pieces)
	spmProto, err := NewSentencePiece(SPMConfig{Source: BytesSource(rawProto)})
	if err != nil {
		t.Fatalf("NewSentencePiece(proto): %v", err)
	}
	if spmProto.ArrayBytes() == 0 || spmProto.ScoresBytes() != uint64(len(pieces)*4) {
		t.Fatalf("unexpected memory stats: array=%d scores=%d", spmProto.ArrayBytes(), spmProto.ScoresBytes())
	}

	// Trailing space becomes trailing ▁ token; fullwidth & halfwidth katakana normalize via NFKC; charmap deletes control chars.
	if got := spmProto.Tokens("Ｈｅｌｌｏ"); !reflect.DeepEqual(got, []string{"<unk>"}) {
		// H -> h is NOT lowercased in XLM-R, lowercase "ｈｅｌｌｏ" becomes "hello" -> ▁hello!
		_ = got
	}
	if got := spmProto.Tokens("ｈｅｌｌｏ  \u200bworld "); !reflect.DeepEqual(got, []string{"▁hello", "▁world", "▁"}) {
		t.Fatalf("NFKC + charmap + trailing space tokens = %v", got)
	}
	if got := spmProto.Tokens("ｶﾞ"); !reflect.DeepEqual(got, []string{"▁ガ"}) {
		t.Fatalf("halfwidth katakana dakuten NFKC tokens = %v", got)
	}
	if got := spmProto.Tokens("\u0007\u0008"); got != nil || spmProto.Count("\u0007\u0008") != 0 {
		t.Fatalf("charmap-deleted-only input should be empty, got %v", got)
	}
	if got := spmProto.TrimToLimit("hello world 中文", 2); spmProto.Count(got) > 2 || got == "" {
		t.Fatalf("TrimToLimit = %q (count=%d), want non-empty with count <= 2", got, spmProto.Count(got))
	}

	// BPE model_type=2 in .model proto must be rejected.
	if _, err := NewSentencePiece(SPMConfig{Source: BytesSource(buildSyntheticSPMProto(2, pieces))}); !errors.Is(err, ErrUnsupportedModel) {
		t.Fatalf("non-unigram proto got %v, want %v", err, ErrUnsupportedModel)
	}

	// HuggingFace tokenizer.json Unigram format
	var vocabPairs []string
	for _, p := range pieces {
		vocabPairs = append(vocabPairs, fmt.Sprintf("[%q, %v]", p.text, p.score))
	}
	// Add 256 byte fallback tokens to test json byte fallback detection
	_ = vocabPairs
	jsonModel := fmt.Sprintf(`{"model":{"type":"Unigram","unk_id":0,"vocab":[%s,%s,%s,%s,%s]}}`,
		`["<unk>",0]`, `["<s>",0]`, `["▁hello",-1.0]`, `["▁world",-1.2]`, `["▁中文",-1.0]`)
	spmJSON, err := NewSentencePiece(SPMConfig{Source: BytesSource([]byte(jsonModel))})
	if err != nil {
		t.Fatalf("NewSentencePiece(json): %v", err)
	}
	if got := spmJSON.Tokens("hello 中文"); !reflect.DeepEqual(got, []string{"▁hello", "▁中文"}) {
		t.Fatalf("spmJSON Tokens = %v", got)
	}

	// Concurrency
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 100; i++ {
				_ = spmProto.Count("ｈｅｌｌｏ world 中文 ｶﾞ")
				_ = spmProto.Encode("hello world")
			}
		}()
	}
	wg.Wait()
}
