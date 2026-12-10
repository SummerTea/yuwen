// Copyright 2025 The InfiniFlow Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Modified/derived for github.com/SummerTea/yuwen (package query/pg).

package pg

import (
	"fmt"
	"math"
	"regexp"
	"strings"
	"unicode"

	"github.com/SummerTea/yuwen/query"
)

const defaultMaxProximityTerms = 4

var reSpaces = regexp.MustCompile(`\s+`)

// Config configures PostgreSQL tsquery translation.
type Config struct {
	Fields            []query.FieldBoost
	MaxProximityTerms int // Max tokens allowed for <1>/<2> cartesian expansion (default 4)
}

// FieldBucket records the PostgreSQL setweight bucket ('A', 'B', 'C', 'D')
// assigned to an input field.
type FieldBucket struct {
	Name   string  `json:"name"`
	Label  byte    `json:"label"`
	Weight float64 `json:"weight"`
}

// Query holds the translated PostgreSQL tsquery components ready for binding into
// SQL `to_tsquery('simple', $1)` and minimum-should-match group checks.
type Query struct {
	TSQuery      string        `json:"tsquery"`
	Groups       []string      `json:"groups,omitempty"`
	MinHits      int           `json:"min_hits"`
	RankWeights  [4]float64    `json:"rank_weights"` // PG ts_rank order {D, C, B, A}, each in [0, 1]
	FieldBuckets []FieldBucket `json:"field_buckets,omitempty"`
	Keywords     []string      `json:"keywords,omitempty"`
}

// EscapeLexeme formats term as a PostgreSQL tsquery single-quoted literal for
// the 'simple' dictionary config, replacing single quotes and backslashes with
// spaces and discarding terms with no word characters.
func EscapeLexeme(term string) string {
	t := strings.ReplaceAll(term, "'", " ")
	t = strings.ReplaceAll(t, `\`, " ")
	t = strings.TrimSpace(reSpaces.ReplaceAllString(t, " "))
	if t == "" || !hasWordRune(t) {
		return ""
	}
	return "'" + t + "'"
}

// ProximityExpr renders a PostgreSQL tsquery proximity expression from tokens.
// For slop == 0 it emits `'t0' <-> 't1' ...`. For slop > 0 and len <= maxTerms
// (default 4) it emulates Lucene slop via `<N>` distance variants.
func ProximityExpr(tokens []string, slop, maxTerms int) string {
	if maxTerms <= 0 {
		maxTerms = defaultMaxProximityTerms
	}
	var lex []string
	for _, tk := range tokens {
		if l := EscapeLexeme(tk); l != "" {
			lex = append(lex, l)
		}
	}
	m := len(lex)
	if m == 0 {
		return ""
	}
	if m == 1 {
		return lex[0]
	}
	if slop <= 0 {
		return strings.Join(lex, " <-> ")
	}
	if m > maxTerms {
		return ""
	}
	if m == 2 {
		parts := make([]string, 0, slop+1)
		for d := 1; d <= slop+1; d++ {
			parts = append(parts, fmt.Sprintf("%s <%d> %s", lex[0], d, lex[1]))
		}
		return strings.Join(parts, " | ")
	}

	maxHop := 2
	if slop < maxHop {
		maxHop = slop
	}
	hopsPerStep := make([]int, 0, maxHop)
	for d := 1; d <= maxHop; d++ {
		hopsPerStep = append(hopsPerStep, d)
	}

	variants := []string{lex[0]}
	for i := 1; i < m; i++ {
		next := make([]string, 0, len(variants)*len(hopsPerStep))
		for _, prefix := range variants {
			for _, d := range hopsPerStep {
				next = append(next, fmt.Sprintf("%s <%d> %s", prefix, d, lex[i]))
			}
		}
		variants = next
	}
	return strings.Join(variants, " | ")
}

// MapFieldWeights maps arbitrary field boosts into PostgreSQL's four
// setweight buckets ('D', 'C', 'B', 'A') and returns normalized ts_rank
// weights {D, C, B, A} strictly within [0.01, 1.0].
func MapFieldWeights(fields []query.FieldBoost) ([]FieldBucket, [4]float64) {
	defaultWeights := [4]float64{0.1, 0.2, 0.4, 1.0}
	if len(fields) == 0 {
		return nil, defaultWeights
	}

	maxBoost := 0.0
	for _, f := range fields {
		if strings.TrimSpace(f.Name) == "" {
			continue
		}
		b := f.Boost
		if b <= 0 {
			b = 1.0
		}
		if b > maxBoost {
			maxBoost = b
		}
	}
	if maxBoost <= 0 {
		return nil, defaultWeights
	}

	buckets := make([]FieldBucket, 0, len(fields))
	var maxByBucket [4]float64 // index 0=D, 1=C, 2=B, 3=A

	for _, f := range fields {
		name := strings.TrimSpace(f.Name)
		if name == "" {
			continue
		}
		b := f.Boost
		if b <= 0 {
			b = 1.0
		}
		ratio := b / maxBoost
		if ratio > 1.0 {
			ratio = 1.0
		}

		var idx int
		var label byte
		switch {
		case ratio >= 0.85:
			idx, label = 3, 'A'
		case ratio >= 0.50:
			idx, label = 2, 'B'
		case ratio >= 0.15:
			idx, label = 1, 'C'
		default:
			idx, label = 0, 'D'
		}

		if ratio > maxByBucket[idx] {
			maxByBucket[idx] = ratio
		}
		buckets = append(buckets, FieldBucket{
			Name:   name,
			Label:  label,
			Weight: math.Round(ratio*10000) / 10000,
		})
	}
	if len(buckets) == 0 {
		return nil, defaultWeights
	}

	// Fill any unpopulated buckets monotonically without overriding populated ones.
	rankWeights := maxByBucket
	if rankWeights[3] == 0 {
		rankWeights[3] = 1.0
	}
	for i := 2; i >= 0; i-- {
		if rankWeights[i] == 0 {
			rankWeights[i] = math.Max(0.01, math.Round((rankWeights[i+1]*0.5)*10000)/10000)
		}
		if rankWeights[i] < 0.01 {
			rankWeights[i] = 0.01
		}
		if rankWeights[i] > 1.0 {
			rankWeights[i] = 1.0
		}
	}
	for i := 0; i < 4; i++ {
		rankWeights[i] = math.Round(rankWeights[i]*10000) / 10000
	}
	return buckets, rankWeights
}

// FormatRankWeights formats rankWeights in PostgreSQL array literal syntax `{D,C,B,A}`.
func FormatRankWeights(w [4]float64) string {
	return fmt.Sprintf("{%g,%g,%g,%g}", w[0], w[1], w[2], w[3])
}

// Translate converts an engine-agnostic [query.Plan] into a PostgreSQL tsquery [Query].
func Translate(plan query.Plan, cfg Config) Query {
	buckets, rankWeights := MapFieldWeights(cfg.Fields)
	res := Query{
		RankWeights:  rankWeights,
		FieldBuckets: buckets,
	}
	if len(plan.Keywords) > 0 {
		res.Keywords = append([]string(nil), plan.Keywords...)
	}
	if plan.IsEmpty() {
		return res
	}

	maxProx := cfg.MaxProximityTerms
	if maxProx <= 0 {
		maxProx = defaultMaxProximityTerms
	}

	groups := make([]string, 0, len(plan.Clauses))
	for _, c := range plan.Clauses {
		if g := translateClause(c, maxProx); g != "" {
			groups = append(groups, g)
		}
	}
	if len(groups) == 0 {
		if simple := Simple(plan); simple != "" {
			res.TSQuery = simple
			res.Groups = []string{simple}
			res.MinHits = 1
		}
		return res
	}

	res.Groups = groups
	if len(groups) == 1 {
		res.TSQuery = groups[0]
	} else {
		var b strings.Builder
		for i, g := range groups {
			if i > 0 {
				b.WriteString(" | ")
			}
			b.WriteByte('(')
			b.WriteString(g)
			b.WriteByte(')')
		}
		res.TSQuery = b.String()
	}
	res.MinHits = calcMinHits(len(groups), plan.MinMatch)
	return res
}

// Simple renders a flat `'t0' | 't1' | ...` PostgreSQL tsquery from plan's base terms.
func Simple(plan query.Plan) string {
	var parts []string
	seen := make(map[string]struct{})
	for _, tk := range plan.SimpleTerms() {
		lex := EscapeLexeme(tk)
		if lex == "" {
			continue
		}
		if _, dup := seen[lex]; dup {
			continue
		}
		seen[lex] = struct{}{}
		parts = append(parts, lex)
	}
	return strings.Join(parts, " | ")
}

func translateClause(c query.Clause, maxProx int) string {
	seen := make(map[string]struct{})
	var frags []string
	addFrag := func(f string) {
		if f == "" {
			return
		}
		if _, dup := seen[f]; dup {
			return
		}
		seen[f] = struct{}{}
		frags = append(frags, f)
	}

	for _, tm := range c.Terms {
		base := EscapeLexeme(tm.Text)
		if base == "" {
			continue
		}
		frag := base

		if len(tm.Synonyms) > 0 {
			var synLex []string
			synSeen := make(map[string]struct{})
			for _, s := range tm.Synonyms {
				if sl := EscapeLexeme(s); sl != "" && sl != base {
					if _, dup := synSeen[sl]; !dup {
						synSeen[sl] = struct{}{}
						synLex = append(synLex, sl)
					}
				}
			}
			if len(synLex) > 0 {
				frag = fmt.Sprintf("(%s | %s)", frag, strings.Join(synLex, " | "))
			}
		}

		if len(tm.FineGrained) > 0 {
			if fgLex := EscapeLexeme(strings.Join(tm.FineGrained, " ")); fgLex != "" {
				frag += " | " + fgLex
			}
			if tm.FineGrainedSlop > 0 && len(tm.FineGrained) >= 2 {
				if prox := ProximityExpr(tm.FineGrained, tm.FineGrainedSlop, maxProx); prox != "" {
					frag += " | (" + prox + ")"
				}
			}
		}

		addFrag(frag)
	}

	for _, prox := range c.Proximities {
		if pExpr := ProximityExpr(prox.Tokens, prox.Slop, maxProx); pExpr != "" {
			if prox.Slop > 0 {
				addFrag("(" + pExpr + ")")
			} else {
				addFrag(pExpr)
			}
		}
	}

	if len(frags) == 0 {
		return ""
	}
	group := strings.Join(frags, " | ")

	if len(c.Synonyms) > 0 {
		var synFrags []string
		synSeen := make(map[string]struct{})
		for _, s := range c.Synonyms {
			if sl := EscapeLexeme(s); sl != "" {
				if _, dup := synSeen[sl]; !dup {
					synSeen[sl] = struct{}{}
					synFrags = append(synFrags, sl)
				}
			}
		}
		if len(synFrags) > 0 {
			group = fmt.Sprintf("(%s | %s)", group, strings.Join(synFrags, " | "))
		}
	}
	return group
}

func hasWordRune(s string) bool {
	for _, r := range s {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			return true
		}
	}
	return false
}

func calcMinHits(n int, minMatch float64) int {
	if n == 0 {
		return 0
	}
	if minMatch <= 0 {
		return 1
	}
	hits := int(math.Floor(minMatch * float64(n)))
	if hits < 1 {
		return 1
	}
	if hits > n {
		return n
	}
	return hits
}
