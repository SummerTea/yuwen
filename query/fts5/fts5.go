package fts5

import (
	"fmt"
	"math"
	"regexp"
	"strings"
	"unicode"

	"github.com/SummerTea/yuwen/query"
)

var (
	reSpaces = regexp.MustCompile(`\s+`)
	reIdent  = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]*$`)
)

// Config configures SQLite FTS5 MATCH translation.
type Config struct {
	Columns      []string           // Ordered FTS5 table columns used to align ColumnWeights for bm25()
	Fields       []query.FieldBoost // Boost weights keyed by column name
	ColumnFilter []string           // Optional FTS5 column filter prefix (e.g. "title" or "{title content}")
}

// Query holds the translated SQLite FTS5 MATCH expression and metadata.
type Query struct {
	MatchExpr     string    `json:"match_expr"`
	Groups        []string  `json:"groups,omitempty"`
	MinHits       int       `json:"min_hits"`
	ColumnWeights []float64 `json:"column_weights,omitempty"`
	Keywords      []string  `json:"keywords,omitempty"`
}

// EscapeTerm wraps term in FTS5 double-quoted string syntax (doubling any
// internal double quotes), preventing FTS5 keyword (AND/OR/NOT/NEAR) or
// punctuation syntax errors. Terms without word characters return "".
func EscapeTerm(term string) string {
	t := strings.TrimSpace(reSpaces.ReplaceAllString(term, " "))
	if t == "" || !hasWordRune(t) {
		return ""
	}
	t = strings.ReplaceAll(t, `"`, `""`)
	return `"` + t + `"`
}

// ProximityExpr renders an FTS5 phrase or NEAR expression.
// For slop <= 0 it emits strict ordered adjacency `"t0" + "t1" ...`.
// For slop > 0 it emits `NEAR("t0" "t1" ..., slop)`.
func ProximityExpr(tokens []string, slop int) string {
	var quoted []string
	for _, tk := range tokens {
		if q := EscapeTerm(tk); q != "" {
			quoted = append(quoted, q)
		}
	}
	if len(quoted) == 0 {
		return ""
	}
	if len(quoted) == 1 {
		return quoted[0]
	}
	if slop <= 0 {
		return strings.Join(quoted, " + ")
	}
	return fmt.Sprintf("NEAR(%s, %d)", strings.Join(quoted, " "), slop)
}

// ColumnWeights computes bm25() column weights ordered to match cfg.Columns.
func ColumnWeights(columns []string, fields []query.FieldBoost) []float64 {
	if len(columns) == 0 {
		return nil
	}
	boostMap := make(map[string]float64, len(fields))
	for _, f := range fields {
		name := strings.TrimSpace(f.Name)
		if name != "" && f.Boost > 0 {
			boostMap[name] = f.Boost
		}
	}
	weights := make([]float64, len(columns))
	for i, col := range columns {
		if w, ok := boostMap[strings.TrimSpace(col)]; ok {
			weights[i] = w
		} else {
			weights[i] = 1.0
		}
	}
	return weights
}

// Translate converts an engine-agnostic [query.Plan] into a SQLite FTS5 [Query].
func Translate(plan query.Plan, cfg Config) Query {
	res := Query{
		ColumnWeights: ColumnWeights(cfg.Columns, cfg.Fields),
	}
	if len(plan.Keywords) > 0 {
		res.Keywords = append([]string(nil), plan.Keywords...)
	}
	if plan.IsEmpty() {
		return res
	}

	colPrefix := formatColumnFilter(cfg.ColumnFilter)
	groups := make([]string, 0, len(plan.Clauses))
	for _, c := range plan.Clauses {
		if g := translateClause(c); g != "" {
			if colPrefix != "" {
				g = colPrefix + " : (" + g + ")"
			}
			groups = append(groups, g)
		}
	}
	if len(groups) == 0 {
		if simple := Simple(plan, cfg); simple != "" {
			res.MatchExpr = simple
			res.Groups = []string{simple}
			res.MinHits = 1
		}
		return res
	}

	res.Groups = groups
	if len(groups) == 1 {
		res.MatchExpr = groups[0]
	} else {
		var b strings.Builder
		for i, g := range groups {
			if i > 0 {
				b.WriteString(" OR ")
			}
			b.WriteByte('(')
			b.WriteString(g)
			b.WriteByte(')')
		}
		res.MatchExpr = b.String()
	}
	res.MinHits = calcMinHits(len(groups), plan.MinMatch)
	return res
}

// Simple renders a flat `"t0" OR "t1" OR ...` SQLite FTS5 MATCH string.
func Simple(plan query.Plan, cfg Config) string {
	var parts []string
	seen := make(map[string]struct{})
	for _, tk := range plan.SimpleTerms() {
		qt := EscapeTerm(tk)
		if qt == "" {
			continue
		}
		if _, dup := seen[qt]; dup {
			continue
		}
		seen[qt] = struct{}{}
		parts = append(parts, qt)
	}
	if len(parts) == 0 {
		return ""
	}
	expr := strings.Join(parts, " OR ")
	if colPrefix := formatColumnFilter(cfg.ColumnFilter); colPrefix != "" {
		return colPrefix + " : (" + expr + ")"
	}
	return expr
}

func translateClause(c query.Clause) string {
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
		base := EscapeTerm(tm.Text)
		if base == "" {
			continue
		}
		frag := base

		if len(tm.Synonyms) > 0 {
			var synQuoted []string
			synSeen := make(map[string]struct{})
			for _, s := range tm.Synonyms {
				if sq := EscapeTerm(s); sq != "" && sq != base {
					if _, dup := synSeen[sq]; !dup {
						synSeen[sq] = struct{}{}
						synQuoted = append(synQuoted, sq)
					}
				}
			}
			if len(synQuoted) > 0 {
				frag = fmt.Sprintf("(%s OR %s)", frag, strings.Join(synQuoted, " OR "))
			}
		}

		if len(tm.FineGrained) > 0 {
			if adj := ProximityExpr(tm.FineGrained, 0); adj != "" {
				frag += " OR (" + adj + ")"
			}
			if tm.FineGrainedSlop > 0 && len(tm.FineGrained) >= 2 {
				if near := ProximityExpr(tm.FineGrained, tm.FineGrainedSlop); near != "" {
					frag += " OR " + near
				}
			}
		}

		addFrag(frag)
	}

	for _, prox := range c.Proximities {
		if pExpr := ProximityExpr(prox.Tokens, prox.Slop); pExpr != "" {
			if prox.Slop <= 0 {
				addFrag("(" + pExpr + ")")
			} else {
				addFrag(pExpr)
			}
		}
	}

	if len(frags) == 0 {
		return ""
	}
	group := strings.Join(frags, " OR ")

	if len(c.Synonyms) > 0 {
		var synFrags []string
		synSeen := make(map[string]struct{})
		for _, s := range c.Synonyms {
			if sq := EscapeTerm(s); sq != "" {
				if _, dup := synSeen[sq]; !dup {
					synSeen[sq] = struct{}{}
					synFrags = append(synFrags, sq)
				}
			}
		}
		if len(synFrags) > 0 {
			group = fmt.Sprintf("(%s OR %s)", group, strings.Join(synFrags, " OR "))
		}
	}
	return group
}

func formatColumnFilter(cols []string) string {
	var valid []string
	for _, c := range cols {
		c = strings.TrimSpace(c)
		if reIdent.MatchString(c) {
			valid = append(valid, c)
		}
	}
	switch len(valid) {
	case 0:
		return ""
	case 1:
		return valid[0]
	default:
		return "{" + strings.Join(valid, " ") + "}"
	}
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
