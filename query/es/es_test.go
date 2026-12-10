package es

import (
	"reflect"
	"strings"
	"testing"

	"github.com/SummerTea/yuwen/normalize"
	"github.com/SummerTea/yuwen/query"
	"github.com/SummerTea/yuwen/weight"
)

func TestEscapeTermAndFormatFields(t *testing.T) {
	if got := EscapeTerm("c++ foo:bar [1] a/b"); got != `c\+\+ foo\:bar \[1\] a\/b` {
		t.Fatalf("EscapeTerm got %q", got)
	}
	if got := EscapeTerm("o'reilly"); got != "oreilly" {
		t.Fatalf("EscapeTerm single quote got %q", got)
	}

	fields := FormatFields([]query.FieldBoost{
		{Name: "title_tks", Boost: 10},
		{Name: "content_sm_ltks", Boost: 1},
		{Name: "", Boost: 5},
		{Name: "important_kwd", Boost: 30},
	})
	want := []string{"title_tks^10", "content_sm_ltks", "important_kwd^30"}
	if !reflect.DeepEqual(fields, want) {
		t.Fatalf("FormatFields = %v, want %v", fields, want)
	}
}

func TestTranslateZHAndENAndEdgeCases(t *testing.T) {
	if q := Translate(query.Plan{}, Config{}); q.QueryString != "" || q.MinHits != 0 {
		t.Fatalf("expected empty ES Query for empty plan, got %+v", q)
	}

	zhPlan := query.Plan{
		Language: normalize.LangZH,
		MinMatch: 0.6,
		Keywords: []string{"向量数据库", "配置"},
		Clauses: []query.Clause{
			{
				Text: "向量数据库",
				Terms: []query.WeightedTerm{
					{
						Text:             "向量数据库",
						Weight:           0.8,
						Synonyms:         []string{"向量 库"},
						SynonymBoost:     0.2,
						FineGrained:      []string{"向量", "数据库"},
						FineGrainedSlop:  2,
						FineGrainedBoost: 0.5,
					},
				},
				Synonyms:     []string{"vector db"},
				SelfBoost:    5,
				SynonymBoost: 0.7,
			},
			{
				Text: "c++ 搜索",
				Terms: []query.WeightedTerm{
					{Text: "c++", Weight: 0.000045},
					{Text: "OR", Weight: 0.5},
				},
				Proximities: []query.ProximityPhrase{
					{Tokens: []string{"c++", "搜索"}, Slop: 2, Boost: 1.5},
				},
			},
		},
	}

	q := Translate(zhPlan, Config{
		Fields: []query.FieldBoost{{Name: "title_tks", Boost: 2}},
	})
	if q.MinimumShouldMatch != "60%" {
		t.Fatalf("MinimumShouldMatch = %q, want 60%%", q.MinimumShouldMatch)
	}
	if q.MinHits != 1 {
		t.Fatalf("MinHits = %d, want 1", q.MinHits)
	}
	if !strings.Contains(q.QueryString, `"向量 数据库"~2`) {
		t.Fatalf("missing fine-grained slop in %q", q.QueryString)
	}
	if !strings.Contains(q.QueryString, `c\+\+`) {
		t.Fatalf("c++ not escaped in %q", q.QueryString)
	}
	if !strings.Contains(q.QueryString, `"OR"`) {
		t.Fatalf("Lucene reserved OR must be quoted in %q", q.QueryString)
	}
	if strings.Contains(q.QueryString, "^0)") || strings.Contains(q.QueryString, "^0 ") {
		t.Fatalf("small weight must not round to ^0 in %q", q.QueryString)
	}

	enPlan := query.Plan{
		Language: normalize.LangEN,
		QueryTerms: []weight.Term{
			{Text: "postgresql", Weight: 0.6},
			{Text: "search", Weight: 0.4},
		},
		Clauses: []query.Clause{
			{
				Text: "postgresql search",
				Terms: []query.WeightedTerm{
					{Text: "postgresql", Weight: 0.6},
					{Text: "search", Weight: 0.4, Synonyms: []string{"lookup"}, SynonymBoost: 0.25},
				},
				Proximities: []query.ProximityPhrase{
					{Tokens: []string{"postgresql", "search"}, Slop: 0, Boost: 1.2},
				},
			},
		},
	}
	enQ := Translate(enPlan, Config{})
	if !strings.Contains(enQ.QueryString, `(search^0.4 "lookup"^0.1)`) {
		t.Fatalf("EN synonym boost mismatch: %q", enQ.QueryString)
	}
	if !strings.Contains(enQ.QueryString, `"postgresql search"^1.2`) {
		t.Fatalf("EN bigram phrase mismatch: %q", enQ.QueryString)
	}

	simple := Simple(zhPlan, Config{})
	if !strings.Contains(simple.QueryString, "向量数据库 OR ") {
		t.Fatalf("Simple got %q", simple.QueryString)
	}
}
