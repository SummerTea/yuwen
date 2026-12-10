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
// Modified/derived for github.com/SummerTea/yuwen (package query/es) from
// RAGFlow internal/service/nlp/query_builder.go.

package es

import (
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/SummerTea/yuwen/normalize"
	"github.com/SummerTea/yuwen/query"
)

// Config configures Elasticsearch / OpenSearch Lucene query translation.
type Config struct {
	Fields []query.FieldBoost
}

// Query is the translated Elasticsearch / OpenSearch query_string payload.
type Query struct {
	QueryString        string   `json:"query_string"`
	Fields             []string `json:"fields,omitempty"`
	MinimumShouldMatch string   `json:"minimum_should_match,omitempty"`
	MinHits            int      `json:"min_hits"`
	Keywords           []string `json:"keywords,omitempty"`
}

// EscapeTerm strips single quotes and backslash-escapes Lucene query_string
// special characters.
func EscapeTerm(s string) string {
	s = strings.ReplaceAll(s, "'", "")
	s = strings.TrimSpace(s)
	if s == "" {
		return ""
	}
	var b strings.Builder
	b.Grow(len(s) + 4)
	for i := 0; i < len(s); i++ {
		ch := s[i]
		switch ch {
		case '\\', ':', '{', '}', '/', '[', ']', '-', '*', '?', '"', '(', ')', '|', '+', '~', '^', '!', '&', '<', '>', '=':
			b.WriteByte('\\')
		}
		b.WriteByte(ch)
	}
	return strings.TrimSpace(b.String())
}

// FormatFields formats field boosts in Lucene "field^boost" notation.
func FormatFields(fields []query.FieldBoost) []string {
	if len(fields) == 0 {
		return nil
	}
	out := make([]string, 0, len(fields))
	for _, f := range fields {
		name := strings.TrimSpace(f.Name)
		if name == "" {
			continue
		}
		if f.Boost <= 0 || f.Boost == 1 {
			out = append(out, name)
		} else {
			out = append(out, fmt.Sprintf("%s^%s", name, fmtBoost(f.Boost)))
		}
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

// Translate converts an engine-agnostic [query.Plan] into an Elasticsearch
// Lucene query_string [Query].
func Translate(plan query.Plan, cfg Config) Query {
	res := Query{
		Fields: FormatFields(cfg.Fields),
	}
	if len(plan.Keywords) > 0 {
		res.Keywords = append([]string(nil), plan.Keywords...)
	}
	if plan.IsEmpty() {
		return res
	}

	if plan.Language != normalize.LangZH && len(plan.Clauses) == 1 &&
		len(plan.Clauses[0].Synonyms) == 0 {
		qStr := translateENClause(plan.Clauses[0])
		if qStr == "" {
			return Simple(plan, cfg)
		}
		res.QueryString = qStr
		res.MinHits = 1
		if plan.MinMatch > 0 {
			res.MinimumShouldMatch = fmtPercent(plan.MinMatch)
		}
		return res
	}

	var clauseExprs []string
	for _, c := range plan.Clauses {
		if expr := translateZHClause(c); expr != "" {
			clauseExprs = append(clauseExprs, expr)
		}
	}
	if len(clauseExprs) == 0 {
		return Simple(plan, cfg)
	}

	if len(clauseExprs) == 1 {
		res.QueryString = fmt.Sprintf("(%s)", clauseExprs[0])
	} else {
		var b strings.Builder
		for i, ce := range clauseExprs {
			if i > 0 {
				b.WriteString(" OR ")
			}
			b.WriteByte('(')
			b.WriteString(ce)
			b.WriteByte(')')
		}
		res.QueryString = b.String()
		if plan.MinMatch > 0 {
			res.MinimumShouldMatch = fmtPercent(plan.MinMatch)
		}
	}

	res.MinHits = calcMinHits(len(clauseExprs), plan.MinMatch)
	return res
}

// Simple renders a flat "t1 OR t2 OR ..." Lucene query from plan's base terms.
func Simple(plan query.Plan, cfg Config) Query {
	res := Query{
		Fields: FormatFields(cfg.Fields),
	}
	if len(plan.Keywords) > 0 {
		res.Keywords = append([]string(nil), plan.Keywords...)
	}

	terms := plan.SimpleTerms()
	if len(terms) == 0 {
		return res
	}

	var parts []string
	for _, tk := range terms {
		if rendered := formatBareOrPhrase(tk); rendered != "" {
			parts = append(parts, rendered)
		}
	}
	if len(parts) == 0 {
		return res
	}
	res.QueryString = strings.Join(parts, " OR ")
	res.MinHits = 1
	return res
}

func translateENClause(c query.Clause) string {
	var parts []string
	for _, tm := range c.Terms {
		termExpr := formatBareOrPhrase(tm.Text)
		if termExpr == "" {
			continue
		}
		var synParts []string
		synW := tm.Weight * synFactor(tm.SynonymBoost, 0.25)
		for _, s := range tm.Synonyms {
			if qp := quotePhrase(s); qp != "" {
				synParts = append(synParts, fmt.Sprintf("%s^%s", qp, fmtBoost(synW)))
			}
		}
		if len(synParts) > 0 {
			parts = append(parts, fmt.Sprintf("(%s^%s %s)", termExpr, fmtBoost(tm.Weight), strings.Join(synParts, " ")))
		} else {
			parts = append(parts, fmt.Sprintf("(%s^%s)", termExpr, fmtBoost(tm.Weight)))
		}
	}

	for _, prox := range c.Proximities {
		if len(prox.Tokens) < 2 {
			continue
		}
		joined := quotePhrase(strings.Join(prox.Tokens, " "))
		if joined == "" {
			continue
		}
		if prox.Slop > 0 {
			joined = strings.TrimSuffix(joined, `"`) + fmt.Sprintf(`"~%d`, prox.Slop)
		}
		parts = append(parts, fmt.Sprintf("%s^%s", joined, fmtBoost(prox.Boost)))
	}
	return strings.Join(parts, " ")
}

func translateZHClause(c query.Clause) string {
	var termParts []string
	for _, tm := range c.Terms {
		expr := formatBareOrPhrase(tm.Text)
		if expr == "" {
			continue
		}

		if len(tm.Synonyms) > 0 {
			var synParts []string
			for _, s := range tm.Synonyms {
				if se := formatBareOrPhrase(s); se != "" {
					synParts = append(synParts, se)
				}
			}
			if len(synParts) > 0 {
				sb := synFactor(tm.SynonymBoost, 0.2)
				expr = fmt.Sprintf("(%s OR (%s)^%s)", expr, strings.Join(synParts, " "), fmtBoost(sb))
			}
		}

		if len(tm.FineGrained) > 0 {
			if fgPhrase := quotePhrase(strings.Join(tm.FineGrained, " ")); fgPhrase != "" {
				expr = fmt.Sprintf("%s OR %s", expr, fgPhrase)
				if tm.FineGrainedSlop > 0 && len(tm.FineGrained) >= 2 {
					slopPhrase := strings.TrimSuffix(fgPhrase, `"`) + fmt.Sprintf(`"~%d`, tm.FineGrainedSlop)
					boost := synFactor(tm.FineGrainedBoost, 0.5)
					expr = fmt.Sprintf("%s OR (%s)^%s", expr, slopPhrase, fmtBoost(boost))
				}
			}
		}

		termParts = append(termParts, fmt.Sprintf("(%s)^%s", expr, fmtBoost(tm.Weight)))
	}

	if len(termParts) == 0 {
		return ""
	}
	body := strings.Join(termParts, " ")

	for _, prox := range c.Proximities {
		if len(prox.Tokens) < 2 {
			continue
		}
		if qp := quotePhrase(strings.Join(prox.Tokens, " ")); qp != "" {
			if prox.Slop > 0 {
				body += fmt.Sprintf(` (%s~%d)^%s`, qp, prox.Slop, fmtBoost(prox.Boost))
			} else {
				body += fmt.Sprintf(` (%s)^%s`, qp, fmtBoost(prox.Boost))
			}
		}
	}

	if len(c.Synonyms) > 0 {
		var synParts []string
		for _, s := range c.Synonyms {
			if qp := quotePhrase(s); qp != "" {
				synParts = append(synParts, qp)
			}
		}
		if len(synParts) > 0 {
			selfB := synFactor(c.SelfBoost, 5.0)
			synB := synFactor(c.SynonymBoost, 0.7)
			body = fmt.Sprintf("(%s)^%s OR (%s)^%s", body, fmtBoost(selfB), strings.Join(synParts, " OR "), fmtBoost(synB))
		}
	}

	return body
}

func formatBareOrPhrase(s string) string {
	trimmed := strings.TrimSpace(strings.ReplaceAll(s, "'", ""))
	if trimmed == "" {
		return ""
	}
	if strings.ContainsAny(trimmed, " \t") || isLuceneReserved(trimmed) {
		return quotePhrase(trimmed)
	}
	return EscapeTerm(trimmed)
}

func quotePhrase(s string) string {
	s = strings.TrimSpace(strings.ReplaceAll(s, "'", ""))
	if s == "" {
		return ""
	}
	s = strings.ReplaceAll(s, `\`, `\\`)
	s = strings.ReplaceAll(s, `"`, `\"`)
	return `"` + s + `"`
}

func isLuceneReserved(s string) bool {
	switch s {
	case "AND", "OR", "NOT", "TO":
		return true
	default:
		return false
	}
}

func synFactor(v, fallback float64) float64 {
	if v > 0 {
		return v
	}
	return fallback
}

func fmtBoost(v float64) string {
	if v <= 0 {
		return "0"
	}
	if v < 1e-4 {
		return strconv.FormatFloat(v, 'g', 4, 64)
	}
	s := strconv.FormatFloat(v, 'f', 4, 64)
	s = strings.TrimRight(s, "0")
	s = strings.TrimRight(s, ".")
	if s == "" {
		return "0"
	}
	return s
}

func fmtPercent(r float64) string {
	pct := int(math.Round(r * 100))
	if pct < 0 {
		pct = 0
	}
	if pct > 100 {
		pct = 100
	}
	return fmt.Sprintf("%d%%", pct)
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
