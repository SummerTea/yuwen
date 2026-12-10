package query

import (
	"math"
	"strings"

	"github.com/SummerTea/yuwen/normalize"
	"github.com/SummerTea/yuwen/weight"
)

// SynonymLookup is the minimal consumer-side interface for optional synonym
// expansion inside Planner. *weight.Synonym implements it directly.
type SynonymLookup interface {
	Lookup(term string, topN int) []string
}

// FieldBoost specifies a search field/column name and its relative relevance boost.
type FieldBoost struct {
	Name  string  `json:"name"`
	Boost float64 `json:"boost"`
}

// ProximityPhrase represents a multi-token ordered or slop-bounded proximity
// constraint emitted within a Clause.
type ProximityPhrase struct {
	Tokens []string `json:"tokens"`
	Slop   int      `json:"slop"`
	Boost  float64  `json:"boost"`
}

// WeightedTerm represents a single clean query term along with optional
// expanded synonyms and fine-grained sub-tokens.
type WeightedTerm struct {
	Text             string   `json:"text"`
	Weight           float64  `json:"weight"`
	Synonyms         []string `json:"synonyms,omitempty"`
	SynonymBoost     float64  `json:"synonym_boost,omitempty"`
	FineGrained      []string `json:"fine_grained,omitempty"`
	FineGrainedSlop  int      `json:"fine_grained_slop,omitempty"`
	FineGrainedBoost float64  `json:"fine_grained_boost,omitempty"`
}

// Clause represents one top-level query group/segment (e.g. for
// minimum-should-match clause counting across retrieval backends).
type Clause struct {
	Text         string            `json:"text"`
	Terms        []WeightedTerm    `json:"terms"`
	Proximities  []ProximityPhrase `json:"proximities,omitempty"`
	Synonyms     []string          `json:"synonyms,omitempty"`
	SelfBoost    float64           `json:"self_boost,omitempty"`
	SynonymBoost float64           `json:"synonym_boost,omitempty"`
}

// Plan is an engine-independent weighted query plan produced by [Planner].
// Every string inside Plan is unescaped and ready for dialect translation.
type Plan struct {
	OriginalQuery string         `json:"original_query"`
	Normalized    string         `json:"normalized"`
	Language      normalize.Lang `json:"language"`
	Clauses       []Clause       `json:"clauses,omitempty"`
	QueryTerms    []weight.Term  `json:"query_terms,omitempty"`
	Keywords      []string       `json:"keywords,omitempty"`
	MinMatch      float64        `json:"min_match"`
}

// IsEmpty reports whether the plan contains no query clauses.
func (p Plan) IsEmpty() bool {
	return len(p.Clauses) == 0
}

// MinHits computes the integer minimum number of clauses that must match using
// floor(MinMatch * len(Clauses)) semantics clamped to [1, len(Clauses)], or 0
// when the plan is empty.
func (p Plan) MinHits() int {
	n := len(p.Clauses)
	if n == 0 {
		return 0
	}
	if p.MinMatch <= 0 {
		return 1
	}
	hits := int(math.Floor(p.MinMatch * float64(n)))
	if hits < 1 {
		return 1
	}
	if hits > n {
		return n
	}
	return hits
}

// SimpleTerms extracts deduplicated base query terms in appearance order,
// falling back to whitespace-split Normalized text if Clauses has no terms.
func (p Plan) SimpleTerms() []string {
	seen := make(map[string]struct{})
	var out []string
	add := func(t string) {
		t = strings.TrimSpace(t)
		if t == "" {
			return
		}
		if _, ok := seen[t]; ok {
			return
		}
		seen[t] = struct{}{}
		out = append(out, t)
	}

	for _, c := range p.Clauses {
		for _, tm := range c.Terms {
			add(tm.Text)
		}
	}
	if len(out) == 0 && p.Normalized != "" {
		for _, f := range strings.Fields(p.Normalized) {
			add(f)
		}
	}
	return out
}
