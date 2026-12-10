package query

import (
	"encoding/json"
	"errors"
	"math"
	"reflect"
	"strings"
	"testing"

	"github.com/SummerTea/yuwen/normalize"
	"github.com/SummerTea/yuwen/weight"
)

type stubTokenizer struct {
	seg map[string][]string
	fg  map[string][]string
}

func (s *stubTokenizer) SegmentStrings(text string) []string {
	if res, ok := s.seg[text]; ok {
		return res
	}
	return strings.Fields(text)
}

func (s *stubTokenizer) FineGrained(tokens []string) []string {
	var out []string
	for _, tk := range tokens {
		if res, ok := s.fg[tk]; ok {
			out = append(out, res...)
			continue
		}
		out = append(out, strings.Fields(tk)...)
	}
	return out
}

func (s *stubTokenizer) Lookup(term string) (int, string, bool) {
	switch term {
	case "向量", "数据库", "向量数据库":
		return 1000, "n", true
	case "配置":
		return 5000, "v", true
	case "向量库":
		return 800, "n", true
	default:
		return 0, "", false
	}
}

type stubSynonyms map[string][]string

func (s stubSynonyms) Lookup(term string, topN int) []string {
	res := s[term]
	if topN > 0 && len(res) > topN {
		return res[:topN]
	}
	return res
}

func newTestPlanner(t *testing.T, cfgModifier func(*PlannerConfig)) *Planner {
	t.Helper()
	tok := &stubTokenizer{
		seg: map[string][]string{
			"向量数据库配置":         {"向量数据库", "配置"},
			"向量数据库":           {"向量数据库"},
			"向量 数据库":          {"向量", "数据库"},
			"向量 库":           {"向量", "库"},
			"检索 引擎":          {"检索", "引擎"},
			"postgresql full text search": {"postgresql", "full", "text", "search"},
			"检索":             {"检索"},
		},
		fg: map[string][]string{
			"向量数据库": {"向量", "数据", "数据库"},
			"搜索引擎":  {"搜索", "引擎"},
		},
	}
	calc, err := weight.NewCalculator(weight.Config{
		Tokenizer:          tok,
		DisableDefaultNER:  true,
		DisableDefaultStop: true,
		StopWords:          []string{"的", "和"},
	})
	if err != nil {
		t.Fatalf("NewCalculator failed: %v", err)
	}
	syns := stubSynonyms{
		"向量数据库": {"向量 库"},
		"search": {"lookup", "query"},
	}
	cfg := PlannerConfig{
		Tokenizer:  tok,
		Calculator: calc,
		Synonym:    syns,
	}
	if cfgModifier != nil {
		cfgModifier(&cfg)
	}
	p, err := NewPlanner(cfg)
	if err != nil {
		t.Fatalf("NewPlanner failed: %v", err)
	}
	return p
}

func TestNewPlannerErrors(t *testing.T) {
	tok := &stubTokenizer{}
	calc, _ := weight.NewCalculator(weight.Config{Tokenizer: tok, DisableDefaultNER: true, DisableDefaultStop: true})
	if _, err := NewPlanner(PlannerConfig{Calculator: calc}); !errors.Is(err, ErrNilTokenizer) {
		t.Fatalf("expected ErrNilTokenizer, got %v", err)
	}
	if _, err := NewPlanner(PlannerConfig{Tokenizer: tok}); !errors.Is(err, ErrNilCalculator) {
		t.Fatalf("expected ErrNilCalculator, got %v", err)
	}
}

func TestBuildZHAndENAndOptions(t *testing.T) {
	p := newTestPlanner(t, nil)

	// Chinese query with traditional characters, fullwidth punct, and question words
	zhPlan := p.Build("請問：向量數據庫怎麼配置？")
	if zhPlan.IsEmpty() {
		t.Fatal("expected non-empty Chinese plan")
	}
	if zhPlan.Language != normalize.LangZH {
		t.Fatalf("Language = %q, want zh", zhPlan.Language)
	}
	if zhPlan.MinMatch != 0.6 {
		t.Fatalf("MinMatch = %v, want 0.6", zhPlan.MinMatch)
	}
	if len(zhPlan.Clauses) == 0 || len(zhPlan.Clauses[0].Terms[0].FineGrained) == 0 {
		t.Fatalf("expected fine-grained terms on 向量数据库: %+v", zhPlan.Clauses)
	}
	var sum float64
	for _, qt := range zhPlan.QueryTerms {
		sum += qt.Weight
	}
	if math.Abs(sum-1.0) > 1e-9 {
		t.Fatalf("QueryTerms sum = %v, want 1.0", sum)
	}

	// English query with adjacent bigram proximities & synonyms
	enPlan := p.Build("How to configure PostgreSQL full text search?")
	if enPlan.IsEmpty() {
		t.Fatal("expected non-empty EN plan")
	}
	if enPlan.Language != normalize.LangEN {
		t.Fatalf("Language = %q, want en", enPlan.Language)
	}
	if enPlan.MinMatch != 0 {
		t.Fatalf("EN MinMatch = %v, want 0", enPlan.MinMatch)
	}
	if len(enPlan.Clauses) != 1 || len(enPlan.Clauses[0].Proximities) == 0 {
		t.Fatalf("expected EN adjacent bigram proximities: %+v", enPlan.Clauses)
	}

	// Empty & punctuation-only queries
	if emptyPlan := p.Build("   ！？？  "); !emptyPlan.IsEmpty() {
		t.Fatalf("expected empty plan for punctuation only, got %+v", emptyPlan)
	}

	// WithoutSynonyms option + JSON roundtrip
	noSyn := p.Build("PostgreSQL search", WithoutSynonyms())
	for _, tm := range noSyn.Clauses[0].Terms {
		if len(tm.Synonyms) > 0 {
			t.Fatalf("WithoutSynonyms should suppress synonyms, got %v", tm.Synonyms)
		}
	}

	raw, err := json.Marshal(zhPlan)
	if err != nil {
		t.Fatalf("json.Marshal(Plan) failed: %v", err)
	}
	var decoded Plan
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatalf("json.Unmarshal(Plan) failed: %v", err)
	}
	if !reflect.DeepEqual(zhPlan, decoded) {
		t.Fatalf("Plan JSON round-trip mismatch")
	}
}

func TestKeywordCapDoesNotTruncateTerms(t *testing.T) {
	p := newTestPlanner(t, func(cfg *PlannerConfig) {
		cfg.MaxKeywords = 2 // tiny keyword limit
		cfg.Synonym = stubSynonyms{
			"alpha": {"syn1", "syn2", "syn3", "syn4"},
		}
	})

	plan := p.Build("alpha beta gamma delta", WithLanguage(normalize.LangEN))
	if len(plan.Keywords) != 2 {
		t.Fatalf("expected Keywords capped at 2, got %v", plan.Keywords)
	}
	if len(plan.Clauses) != 1 || len(plan.Clauses[0].Terms) != 4 {
		t.Fatalf("MaxKeywords must NOT truncate Clause.Terms; got %d terms", len(plan.Clauses[0].Terms))
	}
}

func TestMinHitsAndSimpleTermsAndParagraph(t *testing.T) {
	if hits := (Plan{}).MinHits(); hits != 0 {
		t.Fatalf("empty MinHits = %d, want 0", hits)
	}
	for n := 1; n <= 6; n++ {
		p := Plan{
			Clauses:  make([]Clause, n),
			MinMatch: 0.6,
		}
		want := max(1, int(math.Floor(0.6*float64(n))))
		if got := p.MinHits(); got != want {
			t.Fatalf("n=%d MinHits=%d, want %d", n, got, want)
		}
	}

	p := newTestPlanner(t, nil)
	para := p.BuildParagraph("向量数据库 检索 性能 调优", []string{"ragflow"}, 5)
	if para.IsEmpty() || len(para.SimpleTerms()) < 2 {
		t.Fatalf("BuildParagraph unexpected result: %+v", para)
	}
}
