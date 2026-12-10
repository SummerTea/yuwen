package score

import (
	"math"
	"testing"

	"github.com/SummerTea/yuwen/weight"
)

// Parity cases ported from upstream RAGFlow:
// - internal/service/nlp/reranker_normalize_test.go
// - internal/service/nlp/reranker_similarity_test.go
// - internal/service/nlp/reranker_rank_feature_test.go

func TestRAGFlowCompat_Normalize(t *testing.T) {
	t.Run("out of range rescaled", func(t *testing.T) {
		cases := []struct {
			name string
			in   []float64
			want []float64
		}{
			{"mixed-sign logits", []float64{10.0, -3.0, 0.0}, []float64{1.0, 0.0, 3.0 / 13.0}},
			{"positive logits", []float64{100.0, 50.0, 75.0}, []float64{1.0, 0.0, 0.5}},
			{"negative-only logits", []float64{-1.0, -5.0, -3.0}, []float64{1.0, 0.0, 0.5}},
		}
		for _, tc := range cases {
			orig := append([]float64(nil), tc.in...)
			got := Normalize(tc.in)
			if !floatsNear(got, tc.want, 1e-9) {
				t.Errorf("%s: got %v, want %v", tc.name, got, tc.want)
			}
			// Verify input slice is NOT mutated (yuwen ownership rule).
			if !floatsNear(tc.in, orig, 0) {
				t.Errorf("%s: Normalize mutated caller input slice", tc.name)
			}
		}
	})

	t.Run("calibrated [0,1] preserved", func(t *testing.T) {
		for _, in := range [][]float64{
			{0.9, 0.1, 0.5},
			{0.8, 0.8, 0.8},
			{1.0},
			{0.0, 1.0, 0.42},
		} {
			got := Normalize(in)
			if !floatsNear(got, in, 1e-9) {
				t.Fatalf("in=%v got %v", in, got)
			}
		}
	})

	t.Run("spreadless out of range clamped", func(t *testing.T) {
		cases := []struct {
			in, want []float64
		}{
			{[]float64{5.0}, []float64{1.0}},
			{[]float64{-3.0}, []float64{0.0}},
			{[]float64{5.0, 5.0, 5.0}, []float64{1.0, 1.0, 1.0}},
			{[]float64{-2.0, -2.0, -2.0}, []float64{0.0, 0.0, 0.0}},
		}
		for _, tc := range cases {
			got := Normalize(tc.in)
			if !floatsNear(got, tc.want, 1e-9) {
				t.Fatalf("in=%v got %v, want %v", tc.in, got, tc.want)
			}
		}
	})
}

func TestRAGFlowCompat_CosineAndHybridAndTokenScorer(t *testing.T) {
	// Cosine basic + degenerate + non-finite guard
	if got := Cosine([]float64{1, 2, 3}, []float64{1, 2, 3}); math.Abs(got-1.0) > 1e-9 {
		t.Fatalf("identical cosine = %v", got)
	}
	if got := Cosine([]float64{1, 2}, []float64{2, 4}); math.Abs(got-1.0) > 1e-9 {
		t.Fatalf("scaled cosine = %v", got)
	}
	if got := Cosine([]float64{1, 2}, []float64{-2, -4}); math.Abs(got+1.0) > 1e-9 {
		t.Fatalf("negative scale cosine = %v", got)
	}
	if got := Cosine([]float64{math.Inf(1), 0}, []float64{1, 0}); math.IsNaN(got) || got != 0 {
		t.Fatalf("non-finite Inf should safely return 0, got %v", got)
	}

	// TokenScorer independent 0.4/0.6 oracle with repeated terms
	qTerms := []weight.Term{
		{Text: "alpha", Weight: 0.3},
		{Text: "beta", Weight: 0.2},
		{Text: "alpha", Weight: 0.3},
		{Text: "gamma", Weight: 0.2},
	}
	scorer := NewTokenScorer(qTerms, TokenScoreConfig{})
	// Exact doc matching all features
	if got := scorer.Score([]string{"alpha", "beta", "alpha", "gamma"}); math.Abs(got-1.0) > 1e-9 {
		t.Fatalf("full overlap score = %v, want 1.0", got)
	}
	// Disjoint doc -> exact 0
	if got := scorer.Score([]string{"omega"}); got != 0 {
		t.Fatalf("disjoint score = %v, want 0", got)
	}
	// Partial doc ("alpha" only): both unigram alpha occurrences sum to (0.3+0.3)*0.4 = 0.24
	total := (0.3+0.2+0.3+0.2)*0.4 + (0.3+0.3+0.3)*0.6 // unigrams=0.4, bigrams=(ab=0.3, ba=0.3, ag=0.3)*0.6=0.54 -> 0.94
	wantAlphaOnly := 0.24 / total
	if got := scorer.Score([]string{"alpha"}); math.Abs(got-wantAlphaOnly) > 1e-9 {
		t.Fatalf("repeated alpha partial = %v, want %v", got, wantAlphaOnly)
	}

	// Hybrid all-zero fallback must not alias textScores
	text := []float64{0.75}
	hyb := Hybrid(text, []float64{0}, 0.3, 0.7)
	hyb[0] += 10
	if text[0] != 0.75 {
		t.Fatal("Hybrid aliased textScores slice")
	}
}

func TestRAGFlowCompat_TagSimilarityFormula(t *testing.T) {
	queryTags := map[string]float64{"tag_a": 2.0, "tag_b": 1.0}
	docTags := map[string]float64{"tag_a": 0.6, "tag_b": 0.8}
	// (2*0.6 + 1*0.8) / |(0.6,0.8)| / |(2,1)| = 2.0 / 1.0 / sqrt(5)
	want := 2.0 / math.Sqrt(5.0)
	if got := TagSimilarity(queryTags, docTags); math.Abs(got-want) > 1e-9 {
		t.Fatalf("TagSimilarity = %v, want %v", got, want)
	}

	// Unknown tag in doc increases doc denominator, lowering tag similarity.
	knownOnly := TagSimilarity(map[string]float64{"tag_a": 1}, map[string]float64{"tag_a": 1})
	withUnknown := TagSimilarity(map[string]float64{"tag_a": 1}, map[string]float64{"tag_a": 1, "unknown": 1})
	if withUnknown >= knownOnly {
		t.Fatalf("unknown tag should lower TagSimilarity: %v vs %v", withUnknown, knownOnly)
	}

	// Zero-norm maps return 0 without NaN.
	if got := TagSimilarity(queryTags, map[string]float64{"tag_a": 0, "tag_b": 0}); got != 0 || math.IsNaN(got) {
		t.Fatalf("zero-norm TagSimilarity = %v, want 0", got)
	}
}

func floatsNear(a, b []float64, tol float64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if math.Abs(a[i]-b[i]) > tol {
			return false
		}
	}
	return true
}
