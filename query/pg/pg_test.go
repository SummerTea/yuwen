package pg

import (
	"reflect"
	"strings"
	"testing"

	"github.com/SummerTea/yuwen/normalize"
	"github.com/SummerTea/yuwen/query"
)

func TestEscapeLexemeAndProximity(t *testing.T) {
	if got := EscapeLexeme("o'reilly\\foo"); got != "'o reilly foo'" {
		t.Fatalf("EscapeLexeme = %q", got)
	}
	if got := EscapeLexeme("...---'''"); got != "" {
		t.Fatalf("punctuation-only lexeme should drop, got %q", got)
	}

	if got := ProximityExpr([]string{"a", "b"}, 2, 4); got != "'a' <1> 'b' | 'a' <2> 'b' | 'a' <3> 'b'" {
		t.Fatalf("m=2 slop=2 got %q", got)
	}
	m3 := ProximityExpr([]string{"a", "b", "c"}, 2, 4)
	if strings.Count(m3, "|")+1 != 4 {
		t.Fatalf("m=3 slop=2 expected 4 variants, got %q", m3)
	}
	m4 := ProximityExpr([]string{"a", "b", "c", "d"}, 2, 4)
	if strings.Count(m4, "|")+1 != 8 {
		t.Fatalf("m=4 slop=2 expected 8 variants, got %q", m4)
	}
	if got := ProximityExpr([]string{"a", "b", "c", "d", "e"}, 2, 4); got != "" {
		t.Fatalf("m=5 slop=2 should omit, got %q", got)
	}
	if got := ProximityExpr([]string{"full", "text"}, 0, 4); got != "'full' <-> 'text'" {
		t.Fatalf("slop=0 got %q", got)
	}
}

func TestMapFieldWeightsAndTranslate(t *testing.T) {
	fields := []query.FieldBoost{
		{Name: "important_kwd", Boost: 30},
		{Name: "important_tks", Boost: 20},
		{Name: "title_tks", Boost: 10},
		{Name: "content_ltks", Boost: 2},
	}
	buckets, weights := MapFieldWeights(fields)
	wantLabels := []byte{'A', 'B', 'C', 'D'}
	for i, b := range buckets {
		if b.Label != wantLabels[i] {
			t.Fatalf("bucket %d label = %c, want %c", i, b.Label, wantLabels[i])
		}
	}
	for i, w := range weights {
		if w <= 0 || w > 1.0 {
			t.Fatalf("RankWeights[%d] = %v outside (0,1]", i, w)
		}
	}

	plan := query.Plan{
		Language: normalize.LangZH,
		MinMatch: 0.6,
		Keywords: []string{"向量数据库"},
		Clauses: []query.Clause{
			{
				Text: "向量数据库",
				Terms: []query.WeightedTerm{
					{
						Text:             "向量数据库",
						Weight:           0.7,
						Synonyms:         []string{"向量 库"},
						FineGrained:      []string{"向量", "数据库"},
						FineGrainedSlop:  2,
						FineGrainedBoost: 0.5,
					},
				},
			},
			{Text: "检索", Terms: []query.WeightedTerm{{Text: "检索", Weight: 0.3}}},
			{Text: "性能", Terms: []query.WeightedTerm{{Text: "性能", Weight: 0.3}}},
			{Text: "优化", Terms: []query.WeightedTerm{{Text: "优化", Weight: 0.3}}},
		},
	}

	q := Translate(plan, Config{Fields: fields})
	if len(q.Groups) != 4 || q.MinHits != 2 { // floor(0.6 * 4) == 2
		t.Fatalf("Groups=%d MinHits=%d, want 4 groups and MinHits=2", len(q.Groups), q.MinHits)
	}
	if strings.Contains(q.TSQuery, "^") || strings.Contains(q.TSQuery, ":A") {
		t.Fatalf("PG tsquery must not contain Lucene ^ or :A weights: %q", q.TSQuery)
	}
	if !strings.Contains(q.TSQuery, "'向量' <1> '数据库'") {
		t.Fatalf("missing fine-grained proximity in %q", q.TSQuery)
	}

	if simple := Simple(plan); !reflect.DeepEqual(strings.Split(simple, " | "), []string{"'向量数据库'", "'检索'", "'性能'", "'优化'"}) {
		t.Fatalf("Simple got %q", simple)
	}
}
