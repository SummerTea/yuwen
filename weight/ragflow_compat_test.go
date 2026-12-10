package weight

import (
	"math"
	"reflect"
	"strings"
	"testing"
)

// Parity cases ported from upstream RAGFlow:
// - test/fixtures/term_weight_oov.json
// - internal/service/nlp/term_weight_test.go
// - internal/service/nlp/synonym_test.go

func TestRAGFlowCompat_AlphabeticOOVFixture(t *testing.T) {
	// Exact cases from upstream test/fixtures/term_weight_oov.json.
	cases := []struct {
		term string
		want *float64
	}{
		{"a", floatPtr(300)},
		{"the", floatPtr(300)},
		{"Café", floatPtr(212)},
		{"maior", floatPtr(150)},
		{"κόσμος", floatPtr(106)},
		{"привет", floatPtr(106)},
		{"largest", floatPtr(75)},
		{"supplier", floatPtr(53)},
		{"equipment", floatPtr(38)},
		{"équipement", floatPtr(27)},
		{"hospital-equipment", floatPtr(10)},
		{"北京", nil},
		{"abc123", nil},
		{"hello_world", nil},
		{"...", nil},
	}

	for _, tc := range cases {
		got, ok := alphabeticOOVFrequency(tc.term)
		if tc.want == nil {
			if ok {
				t.Errorf("alphabeticOOVFrequency(%q) = %v, true; want nil", tc.term, got)
			}
			continue
		}
		if !ok || got != *tc.want {
			t.Errorf("alphabeticOOVFrequency(%q) = %v, %v; want %v, true", tc.term, got, ok, *tc.want)
		}
	}
}

func TestRAGFlowCompat_OOVWeightsFavorLongerContentTerms(t *testing.T) {
	emptyTok := &mockTokenizer{}
	calc, err := NewCalculator(Config{
		Tokenizer:          emptyTok,
		DisableDefaultNER:  true,
		DisableDefaultStop: true,
	})
	if err != nil {
		t.Fatalf("NewCalculator failed: %v", err)
	}

	terms := []string{"was", "largest", "supplier", "equipment"}
	weights := calc.Weights(terms, false)
	if len(weights) != len(terms) {
		t.Fatalf("Weights returned %d terms; want %d", len(weights), len(terms))
	}
	for i := 1; i < len(weights); i++ {
		if weights[i-1].Weight >= weights[i].Weight {
			t.Fatalf("weights not strictly increasing with OOV term length: %+v", weights)
		}
	}

	// Corpus document frequency overrides OOV heuristic.
	withDF := calc.WithOverlay(CalculatorOverlay{
		AddDocFreq: map[string]int{"equipment": 1_000_000},
	})
	dfWeights := withDF.Weights([]string{"supplier", "equipment"}, false)
	if dfWeights[1].Weight >= dfWeights[0].Weight {
		t.Fatalf("expected high-DF equipment to score lower than supplier: %+v", dfWeights)
	}
}

func TestRAGFlowCompat_PretokenPunctuationRules(t *testing.T) {
	cases := []struct {
		token    string
		isPunct  bool
		keepWait bool
	}{
		{"@abc", true, false},
		{"，abc", true, false},
		{"#x", true, false},
		{"‘x", true, false},
		{"“x", true, false},
		{".5", true, false},
		{"`x", true, false},
		{`\x`, true, false},
		{"]x", true, false},
		{"abc", false, true},
		{"a,b", false, true}, // mid-token punctuation preserved
		{"-5", false, true},
	}

	tok := &mockTokenizer{
		segments: map[string][]string{
			"all": {"@abc", "，abc", "#x", "‘x", "“x", ".5", "`x", `\x`, "]x", "abc", "a,b", "-5"},
		},
	}
	calc, err := NewCalculator(Config{Tokenizer: tok, DisableDefaultNER: true, DisableDefaultStop: true})
	if err != nil {
		t.Fatalf("NewCalculator failed: %v", err)
	}

	for _, tc := range cases {
		if got := rePretokenPunct.MatchString(tc.token); got != tc.isPunct {
			t.Errorf("rePretokenPunct(%q) = %v, want %v", tc.token, got, tc.isPunct)
		}
	}
	gotTokens := calc.Pretoken("all", true, true)
	wantTokens := []string{"abc", "a,b", "-5"}
	if !reflect.DeepEqual(gotTokens, wantTokens) {
		t.Fatalf("Pretoken(all) = %v, want %v", gotTokens, wantTokens)
	}
}

func TestRAGFlowCompat_TokenMergeAndSplit(t *testing.T) {
	calc, err := NewCalculator(Config{
		Tokenizer: &mockTokenizer{},
		NER: map[string]string{
			"function": "func",
			"北京":       "loca",
			"腾讯":       "corp",
		},
	})
	if err != nil {
		t.Fatalf("NewCalculator failed: %v", err)
	}

	mergeCases := []struct {
		name string
		in   []string
		want []string
	}{
		{"single token", []string{"hello"}, []string{"hello"}},
		{"consecutive short tokens", []string{"a", "b", "c"}, []string{"a b c"}},
		{"mixed tokens", []string{"a", "hello", "b"}, []string{"a", "hello", "b"}},
		{"leading single char + multi-char", []string{"多", "工位"}, []string{"多 工位"}},
		{"6 short tokens paired", []string{"a", "b", "c", "d", "e", "f"}, []string{"a b", "c d", "e f"}},
	}
	for _, tc := range mergeCases {
		t.Run(tc.name, func(t *testing.T) {
			if got := calc.TokenMerge(tc.in); !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("TokenMerge(%v) = %v, want %v", tc.in, got, tc.want)
			}
		})
	}

	splitCases := []struct {
		in   string
		want []string
	}{
		{"hello world test", []string{"hello world test"}},
		{"machine learning algorithm", []string{"machine learning algorithm"}},
		{"hello 世界 world", []string{"hello", "世界", "world"}},
		{"hello    world", []string{"hello world"}},
		{"hello function", []string{"hello", "function"}},
	}
	for _, tc := range splitCases {
		if got := calc.Split(tc.in); !reflect.DeepEqual(got, tc.want) {
			t.Fatalf("Split(%q) = %v, want %v", tc.in, got, tc.want)
		}
	}
}

func TestRAGFlowCompat_WeightsAndSynonyms(t *testing.T) {
	tok := &mockTokenizer{
		dict: map[string]struct {
			freq int
			pos  string
		}{
			"hello": {freq: 100, pos: "n"},
			"world": {freq: 200, pos: "n"},
		},
	}
	calc, err := NewCalculator(Config{
		Tokenizer: tok,
		NER: map[string]string{
			"toxicterm": "toxic",
			"corpterm":  "corp",
		},
		DocFreq: map[string]int{
			"hello": 100,
			"world": 200,
		},
	})
	if err != nil {
		t.Fatalf("NewCalculator failed: %v", err)
	}

	wts := calc.Weights([]string{"toxicterm", "normal"}, false)
	if len(wts) != 2 || wts[0].Weight <= wts[1].Weight {
		t.Fatalf("expected NER toxic term > normal term: %+v", wts)
	}

	numWts := calc.Weights([]string{"123,45", "abc"}, false)
	sum := 0.0
	for _, tw := range numWts {
		if tw.Weight < 0 || math.IsNaN(tw.Weight) {
			t.Fatalf("invalid weight %+v", tw)
		}
		sum += tw.Weight
	}
	if math.Abs(sum-1.0) > 1e-9 {
		t.Fatalf("weights sum = %v, want 1.0", sum)
	}

	syn, err := NewSynonym(SynonymConfig{
		DisableDefault: true,
		WordNetFS:      buildSyntheticWordNetFS(),
		Entries: map[string][]string{
			"hello":     {"hi", "greetings", "hey"},
			"UPPER":     {"lower"},
			"two words": {"result"},
		},
	})
	if err != nil {
		t.Fatalf("NewSynonym failed: %v", err)
	}
	if got := syn.Lookup("hello", 2); !reflect.DeepEqual(got, []string{"hi", "greetings"}) {
		t.Fatalf("Lookup topN=2 got %v", got)
	}
	for _, key := range []string{"upper", "UPPER", "Upper"} {
		if got := syn.Lookup(key, 8); !reflect.DeepEqual(got, []string{"lower"}) {
			t.Fatalf("Lookup(%q) got %v", key, got)
		}
	}
	for _, key := range []string{"two words", "two  words", "two\twords", "  two words  "} {
		if got := syn.Lookup(key, 8); !reflect.DeepEqual(got, []string{"result"}) {
			t.Fatalf("Lookup space normalization(%q) got %v", key, got)
		}
	}
	if got := syn.Lookup("test123", 8); len(got) != 0 {
		t.Fatalf("expected non-alphabetic key to skip WordNet, got %v", got)
	}
	if got := syn.Lookup("  car  ", 8); !strings.EqualFold(strings.Join(got, ","), "auto,automobile,motor car") {
		t.Fatalf("expected WordNet synset lemmas for car, got %v", got)
	}
}

func floatPtr(v float64) *float64 {
	return &v
}
