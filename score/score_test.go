package score

import (
	"math"
	"reflect"
	"sync"
	"testing"
	"time"

	"github.com/SummerTea/yuwen/query"
	"github.com/SummerTea/yuwen/weight"
)

func TestCosineAndBatchCosine(t *testing.T) {
	if got := Cosine([]float32{1, 0, 0}, []float32{1, 0, 0}); math.Abs(got-1.0) > 1e-9 {
		t.Fatalf("identical float32 cosine = %v", got)
	}
	if got := Cosine([]float64{1, 0}, []float64{0, 1}); got != 0 {
		t.Fatalf("orthogonal cosine = %v", got)
	}
	if got := Cosine([]float64{1, 2}, []float64{-1, -2}); math.Abs(got+1.0) > 1e-9 {
		t.Fatalf("opposite cosine = %v", got)
	}
	if got := Cosine([]float64{0, 0}, []float64{1, 2}); got != 0 {
		t.Fatalf("zero vector cosine = %v", got)
	}
	if got := Cosine([]float64{1}, []float64{1, 2}); got != 0 {
		t.Fatalf("mismatched length cosine = %v", got)
	}

	batch := BatchCosine([]float32{1, 1, 0}, [][]float32{
		{1, 1, 0},
		{1, 0, 0},
		{0, 0, 0},
	})
	if len(batch) != 3 || math.Abs(batch[0]-1.0) > 1e-6 || math.Abs(batch[1]-math.Sqrt(0.5)) > 1e-6 || batch[2] != 0 {
		t.Fatalf("BatchCosine unexpected: %v", batch)
	}
}

func TestTokenScorerUnigramBigramAndNoCollision(t *testing.T) {
	terms := []weight.Term{
		{Text: "向量", Weight: 0.6},
		{Text: "数据库", Weight: 0.4},
	}
	scorer := NewTokenScorer(terms, TokenScoreConfig{})

	if got := scorer.Score([]string{"向量", "数据库"}); math.Abs(got-1.0) > 1e-9 {
		t.Fatalf("exact sequence score = %v, want 1.0", got)
	}
	// Separated bigrams: only unigrams match -> 0.4*(0.6+0.4) / (0.4*(0.6+0.4) + 0.6*0.6) = 0.4/0.76
	separated := scorer.Score([]string{"向量", "噪声", "数据库"})
	if math.Abs(separated-(0.4/0.76)) > 1e-9 {
		t.Fatalf("separated score = %v, want %v", separated, 0.4/0.76)
	}
	if got := scorer.Score([]string{"无关"}); got != 0 {
		t.Fatalf("unrelated score = %v, want 0", got)
	}

	// Ensure bigram boundary delimiter prevents "a"+"bc" colliding with "ab"+"c"
	sCollision := NewTokenScorer([]weight.Term{
		{Text: "a", Weight: 0.5},
		{Text: "bc", Weight: 0.5},
	}, TokenScoreConfig{UnigramWeight: 0, BigramWeight: 1})
	if got := sCollision.Score([]string{"ab", "c"}); got != 0 {
		t.Fatalf("bigram key collision between a+bc and ab+c: got %v", got)
	}

	plan := query.Plan{QueryTerms: terms}
	fromPlan := NewTokenScorerFromPlan(plan, TokenScoreConfig{})
	if scores := fromPlan.ScoreBatch([][]string{{"向量", "数据库"}, {"向量"}}); len(scores) != 2 || scores[0] <= scores[1] {
		t.Fatalf("ScoreBatch unexpected: %v", scores)
	}

	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 100; i++ {
				_ = fromPlan.Score([]string{"向量", "数据库"})
			}
		}()
	}
	wg.Wait()
}

func TestTokenScorerScoreFields(t *testing.T) {
	terms := []weight.Term{
		{Text: "postgresql", Weight: 0.5},
		{Text: "hnsw", Weight: 0.5},
	}
	scorer := NewTokenScorer(terms, TokenScoreConfig{})

	// 1. Single field reduces identically to Score.
	single := scorer.ScoreFields([]WeightedField{{Tokens: []string{"postgresql", "hnsw"}, Weight: 10}})
	if want := scorer.Score([]string{"postgresql", "hnsw"}); math.Abs(single-want) > 1e-12 {
		t.Fatalf("single-field ScoreFields = %v, want %v", single, want)
	}

	// 2. No artificial cross-field bigrams: "postgresql" at end of title + "hnsw" at start of content
	// should match unigrams only (0.4 / 0.7), not the adjacent bigram (0.3 / 0.7).
	crossField := scorer.ScoreFields([]WeightedField{
		{Tokens: []string{"postgresql"}, Weight: 1},
		{Tokens: []string{"hnsw"}, Weight: 1},
	})
	if want := 0.4 / 0.7; math.Abs(crossField-want) > 1e-9 {
		t.Fatalf("cross-field ScoreFields = %v, want %v (no cross-field bigram)", crossField, want)
	}

	// 3. Field hierarchy: keywords (20) > title (10) > content (2).
	// Missing keywords on DocB/DocC must NOT inflate content-only DocC above title-matched DocB,
	// and adding a partial keyword match on DocA must strictly improve over DocB.
	docA := []WeightedField{
		{Tokens: []string{"postgresql"}, Weight: 20},               // partial keyword hit
		{Tokens: []string{"postgresql", "hnsw"}, Weight: 10},       // full title hit
		{Tokens: []string{"postgresql", "hnsw", "索引"}, Weight: 2},  // full content hit
	}
	docB := []WeightedField{
		{Tokens: nil, Weight: 20},                                  // missing keywords
		{Tokens: []string{"postgresql", "hnsw"}, Weight: 10},       // full title hit
		{Tokens: []string{"postgresql", "hnsw", "索引"}, Weight: 2},  // full content hit
	}
	docC := []WeightedField{
		{Tokens: nil, Weight: 20},                                  // missing keywords
		{Tokens: []string{"运维", "手册"}, Weight: 10},                 // unrelated title
		{Tokens: []string{"postgresql", "hnsw", "索引"}, Weight: 2},  // full content hit only
	}
	docD := []WeightedField{
		{Tokens: nil, Weight: 20},                                  // missing keywords
		{Tokens: nil, Weight: 10},                                  // missing title
		{Tokens: []string{"postgresql", "hnsw", "索引"}, Weight: 2},  // body-only doc
	}

	scores := scorer.ScoreFieldsBatch([][]WeightedField{docA, docB, docC, docD})
	if len(scores) != 4 {
		t.Fatalf("ScoreFieldsBatch len = %d, want 4", len(scores))
	}
	// Exact expected values:
	// docB: all features hit title (10/20 = 0.5) -> 0.5
	// docC & docD: all features hit content only (2/20 = 0.1) -> 0.1
	// docA: unigram "postgresql" (0.2) hits keywords (1.0), unigram "hnsw" (0.2) + bigram (0.3) hit title (0.5)
	//       -> (0.2*1.0 + 0.5*0.5) / 0.7 = 0.45 / 0.7
	wantA := (0.2*1.0 + 0.5*0.5) / 0.7
	if math.Abs(scores[0]-wantA) > 1e-9 {
		t.Fatalf("docA score = %v, want %v", scores[0], wantA)
	}
	if math.Abs(scores[1]-0.5) > 1e-9 {
		t.Fatalf("docB score = %v, want 0.5", scores[1])
	}
	if math.Abs(scores[2]-0.1) > 1e-9 || math.Abs(scores[3]-0.1) > 1e-9 {
		t.Fatalf("docC=%v docD=%v, want both 0.1", scores[2], scores[3])
	}
	if !(scores[0] > scores[1] && scores[1] > scores[2]) {
		t.Fatalf("expected docA > docB > docC, got %v", scores)
	}

	// 4. Degenerate inputs: nil, invalid weights (<=0, NaN, Inf), empty tokens.
	if got := scorer.ScoreFields(nil); got != 0 {
		t.Fatalf("nil fields = %v, want 0", got)
	}
	if got := scorer.ScoreFields([]WeightedField{
		{Tokens: []string{"postgresql"}, Weight: 0},
		{Tokens: []string{"postgresql"}, Weight: -5},
		{Tokens: []string{"postgresql"}, Weight: math.NaN()},
		{Tokens: []string{"postgresql"}, Weight: math.Inf(1)},
	}); got != 0 {
		t.Fatalf("invalid weights = %v, want 0", got)
	}
	if got := scorer.ScoreFieldsBatch(nil); got != nil {
		t.Fatalf("ScoreFieldsBatch(nil) = %v, want nil", got)
	}
}

func TestHybridRRFAndNormalize(t *testing.T) {
	// Zero-vector fallback returns text scores
	text := []float64{0.8, 0.3}
	zeroVec := []float64{0, 0}
	if got := Hybrid(text, zeroVec, 0.3, 0.7); !reflect.DeepEqual(got, text) {
		t.Fatalf("Hybrid zero-vector fallback = %v, want %v", got, text)
	}
	if got := Hybrid(text, []float64{0.5, 1.0}, 0.4, 0.6); math.Abs(got[0]-0.62) > 1e-9 || math.Abs(got[1]-0.72) > 1e-9 {
		t.Fatalf("Hybrid linear blend = %v", got)
	}

	// RRF deduplicates within ranking and breaks ties deterministically
	rrf := RRF([][]string{
		{"d1", "d1", "d2"}, // second d1 ignored (rank 0 for d1, rank 2 for d2)
		{"d2", "d3", "d1"}, // rank 0 for d2, rank 2 for d1 -> exact tie between d1 and d2, d1 first-seen wins
	}, 60)
	if len(rrf) != 3 || rrf[0].ID != "d1" || rrf[1].ID != "d2" || math.Abs(rrf[0].Score-rrf[1].Score) > 1e-12 {
		t.Fatalf("RRF unexpected: %+v", rrf)
	}
	wantScore := 1.0/61.0 + 1.0/63.0
	if math.Abs(rrf[0].Score-wantScore) > 1e-12 {
		t.Fatalf("RRF dedup score = %v, want %v", rrf[0].Score, wantScore)
	}

	// Normalize preserves calibrated [0,1], rescales negative logits, clamps spreadless, never mutates
	calibrated := []float64{0.2, 0.8}
	normCal := Normalize(calibrated)
	if !reflect.DeepEqual(normCal, calibrated) {
		t.Fatalf("calibrated Normalize = %v", normCal)
	}
	normCal[0] = 99
	if calibrated[0] != 0.2 {
		t.Fatal("Normalize aliased input slice")
	}

	logits := []float64{-2.0, 0.0, 2.0}
	normLogits := Normalize(logits)
	if !reflect.DeepEqual(normLogits, []float64{0.0, 0.5, 1.0}) {
		t.Fatalf("Normalize logits = %v", normLogits)
	}
	if got := Normalize([]float64{5.0, 5.0}); !reflect.DeepEqual(got, []float64{1.0, 1.0}) {
		t.Fatalf("Normalize spreadless clamp = %v", got)
	}
}

func TestMMRAndBoosts(t *testing.T) {
	// doc0 & doc1 are identical duplicates most relevant to query; doc2 is orthogonal still relevant
	qVec := []float32{1.0, 0.2}
	docs := [][]float32{
		{1.0, 0.0}, // doc0: high relevance
		{1.0, 0.0}, // doc1: duplicate of doc0
		{0.6, 0.8}, // doc2: diverse relevant
	}

	divOrder := MMR(qVec, docs, 0.5, 3)
	if !reflect.DeepEqual(divOrder, []int{0, 2, 1}) {
		t.Fatalf("MMR diverse order = %v, want [0 2 1]", divOrder)
	}
	pureRel := MMRWithScores([]float64{0.9, 0.8, 0.7}, docs, 1.0, 3)
	if !reflect.DeepEqual(pureRel, []int{0, 1, 2}) {
		t.Fatalf("MMR lambda=1 order = %v, want [0 1 2]", pureRel)
	}

	cfg := TimeDecayConfig{
		Factor:   0.2,
		HalfLife: 30 * 24 * time.Hour,
		Mode:     DecayMultiplicative,
	}
	if got := TimeDecay(0.8, 30*24*time.Hour, cfg); math.Abs(got-0.88) > 1e-9 { // 0.8 + 0.8*0.2*0.5
		t.Fatalf("TimeDecay multiplicative half-life = %v", got)
	}
	if got := TimeDecay(0.5, -5*time.Hour, TimeDecayConfig{Factor: 0.1, HalfLife: time.Hour, Mode: DecayAdditive}); math.Abs(got-0.6) > 1e-9 {
		t.Fatalf("TimeDecay negative age additive = %v", got)
	}

	if got := PageRankBoost(0.8, 0.5, 0.2); math.Abs(got-0.88) > 1e-9 {
		t.Fatalf("PageRankBoost = %v", got)
	}
	tagSim := TagSimilarity(map[string]float64{"ai": 1, "go": 1}, map[string]float64{"ai": 1, "go": 1, "rust": 0})
	if math.Abs(tagSim-1.0) > 1e-9 {
		t.Fatalf("TagSimilarity = %v, want 1.0", tagSim)
	}
}
