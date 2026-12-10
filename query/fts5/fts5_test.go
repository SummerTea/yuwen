package fts5

import (
	"reflect"
	"strings"
	"testing"

	"github.com/SummerTea/yuwen/normalize"
	"github.com/SummerTea/yuwen/query"
)

func TestEscapeTermAndProximityAndColumnWeights(t *testing.T) {
	// Reserved FTS5 keywords and punctuation must be double-quoted safely.
	for _, raw := range []string{"AND", "OR", "NOT", "NEAR", "c++", "foo:bar"} {
		got := EscapeTerm(raw)
		if !strings.HasPrefix(got, `"`) || !strings.HasSuffix(got, `"`) {
			t.Fatalf("EscapeTerm(%q) = %q, must be quoted", raw, got)
		}
	}
	if got := EscapeTerm(`say "hi"`); got != `"say ""hi"""` {
		t.Fatalf("quote escaping got %q", got)
	}
	if got := EscapeTerm("---"); got != "" {
		t.Fatalf("punctuation-only should return empty, got %q", got)
	}

	if got := ProximityExpr([]string{"a", "b"}, 0); got != `"a" + "b"` {
		t.Fatalf("slop=0 proximity got %q", got)
	}
	if got := ProximityExpr([]string{"向量", "数据库"}, 2); got != `NEAR("向量" "数据库", 2)` {
		t.Fatalf("slop=2 NEAR got %q", got)
	}

	cw := ColumnWeights(
		[]string{"title", "keywords", "content"},
		[]query.FieldBoost{{Name: "keywords", Boost: 15}, {Name: "title", Boost: 5}},
	)
	if !reflect.DeepEqual(cw, []float64{5, 15, 1}) {
		t.Fatalf("ColumnWeights = %v, want [5 15 1]", cw)
	}
}

func TestTranslateAndColumnFilter(t *testing.T) {
	plan := query.Plan{
		Language: normalize.LangZH,
		MinMatch: 0.6,
		Keywords: []string{"向量数据库"},
		Clauses: []query.Clause{
			{
				Text: "向量数据库",
				Terms: []query.WeightedTerm{
					{
						Text:            "向量数据库",
						Weight:          0.7,
						Synonyms:        []string{"向量 库"},
						FineGrained:     []string{"向量", "数据库"},
						FineGrainedSlop: 2,
					},
				},
			},
			{
				Text:        "AND query",
				Terms:       []query.WeightedTerm{{Text: "AND", Weight: 0.3}},
				Proximities: []query.ProximityPhrase{{Tokens: []string{"AND", "query"}, Slop: 0}},
			},
		},
	}

	q := Translate(plan, Config{
		Columns:      []string{"title", "content"},
		Fields:       []query.FieldBoost{{Name: "title", Boost: 4}, {Name: "content", Boost: 1}},
		ColumnFilter: []string{"title", "content"},
	})
	if len(q.Groups) != 2 || q.MinHits != 1 {
		t.Fatalf("Groups=%d MinHits=%d", len(q.Groups), q.MinHits)
	}
	if !strings.HasPrefix(q.Groups[0], "{title content} : (") {
		t.Fatalf("expected multi-column filter prefix, got %q", q.Groups[0])
	}
	if !strings.Contains(q.MatchExpr, `NEAR("向量" "数据库", 2)`) {
		t.Fatalf("missing NEAR expression in %q", q.MatchExpr)
	}
	if !strings.Contains(q.MatchExpr, `"AND" + "query"`) {
		t.Fatalf("missing strict adjacent phrase in %q", q.MatchExpr)
	}

	simpleSingle := Simple(plan, Config{ColumnFilter: []string{"content"}})
	if simpleSingle != `content : ("向量数据库" OR "AND")` {
		t.Fatalf("Simple with single ColumnFilter got %q", simpleSingle)
	}
}
