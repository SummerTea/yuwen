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
// Modified/derived for github.com/SummerTea/yuwen (package query) from
// RAGFlow internal/service/nlp/query_builder.go to emit engine-neutral plans.

package query

import (
	"regexp"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/SummerTea/yuwen/normalize"
	"github.com/SummerTea/yuwen/weight"
)

const (
	defaultMinMatch          = 0.6
	defaultMaxClauses        = 64
	defaultMaxTermsPerClause = 256
	defaultMaxKeywords       = 32
	defaultMaxSynonyms       = 8
	defaultParagraphTopN     = 30
)

var (
	reQueryPunct  = regexp.MustCompile(`[ :|\r\n\t,，.。?？/` + "`" + `!！&^%()\[\]{}<>*~'"\\]+`)
	reFinePunct   = regexp.MustCompile(`[ ,\./;'\[\]\\` + "`" + `~!@#$%\^&\*\(\)=\+_<>\?:"\{\}\|，。；'‘’【】、！￥……（）——《》？："""-]+`)
	reSimpleToken = regexp.MustCompile(`^[0-9a-z\.\+#_\*-]+$`)
	reCleanQuote  = regexp.MustCompile(`[ \"'^\\]+`)
	reSingleAlnum = regexp.MustCompile(`^[0-9a-z]$`)
	reLeadSign    = regexp.MustCompile(`^[\+\-]+`)
	reSpaceRun    = regexp.MustCompile(`[ \t]+`)
)

// PlannerConfig configures a [Planner].
type PlannerConfig struct {
	Tokenizer         weight.Tokenizer   // Required
	Calculator        *weight.Calculator // Required
	Synonym           SynonymLookup      // Optional; nil disables synonym expansion
	DefaultMinMatch   float64            // Chinese clause min-match ratio in [0,1]; defaults to 0.6 when <= 0
	MaxClauses        int                // Max clauses emitted per query (default 64)
	MaxTermsPerClause int                // Max weighted terms per clause (default 32)
	MaxKeywords       int                // Max extracted keywords per plan (default 32)
	MaxSynonyms       int                // Max synonyms looked up per term/clause (default 8)
}

type buildOptions struct {
	hasMinMatch     bool
	minMatch        float64
	hasLang         bool
	lang            normalize.Lang
	stemmerLang     string
	disableSynonyms bool
}

// BuildOption configures an individual [Planner.Build] call.
type BuildOption func(*buildOptions)

// WithMinMatch overrides the default minimum-should-match ratio (clamped to [0, 1]).
func WithMinMatch(ratio float64) BuildOption {
	return func(o *buildOptions) {
		o.hasMinMatch = true
		o.minMatch = clampUnit(ratio)
	}
}

// WithLanguage forces routing to either Chinese (LangZH) or non-Chinese query planning.
func WithLanguage(lang normalize.Lang) BuildOption {
	return func(o *buildOptions) {
		o.hasLang = true
		o.lang = lang
	}
}

// WithStemmerLanguage specifies the Snowball stemmer language passed to
// Tokenizer when it implements [weight.LanguageTokenizer].
func WithStemmerLanguage(lang string) BuildOption {
	return func(o *buildOptions) {
		o.stemmerLang = strings.TrimSpace(lang)
	}
}

// WithoutSynonyms disables synonym expansion for a single Build call.
func WithoutSynonyms() BuildOption {
	return func(o *buildOptions) {
		o.disableSynonyms = true
	}
}

// Planner builds immutable, engine-agnostic query [Plan] values.
// It is safe for concurrent use after construction.
type Planner struct {
	tok               weight.Tokenizer
	langTok           weight.LanguageTokenizer
	calc              *weight.Calculator
	syn               SynonymLookup
	defaultMinMatch   float64
	maxClauses        int
	maxTermsPerClause int
	maxKeywords       int
	maxSynonyms       int
}

// NewPlanner constructs a Planner from cfg.
func NewPlanner(cfg PlannerConfig) (*Planner, error) {
	if cfg.Tokenizer == nil {
		return nil, ErrNilTokenizer
	}
	if cfg.Calculator == nil {
		return nil, ErrNilCalculator
	}

	minMatch := cfg.DefaultMinMatch
	if minMatch <= 0 {
		minMatch = defaultMinMatch
	} else {
		minMatch = clampUnit(minMatch)
	}

	maxClauses := cfg.MaxClauses
	if maxClauses <= 0 {
		maxClauses = defaultMaxClauses
	}
	maxTerms := cfg.MaxTermsPerClause
	if maxTerms <= 0 {
		maxTerms = defaultMaxTermsPerClause
	}
	maxKws := cfg.MaxKeywords
	if maxKws <= 0 {
		maxKws = defaultMaxKeywords
	}
	maxSyns := cfg.MaxSynonyms
	if maxSyns <= 0 {
		maxSyns = defaultMaxSynonyms
	}

	var langTok weight.LanguageTokenizer
	if lt, ok := cfg.Tokenizer.(weight.LanguageTokenizer); ok {
		langTok = lt
	}

	return &Planner{
		tok:               cfg.Tokenizer,
		langTok:           langTok,
		calc:              cfg.Calculator,
		syn:               cfg.Synonym,
		defaultMinMatch:   minMatch,
		maxClauses:        maxClauses,
		maxTermsPerClause: maxTerms,
		maxKeywords:       maxKws,
		maxSynonyms:       maxSyns,
	}, nil
}

// Build constructs an engine-neutral weighted query [Plan] from text.
func (p *Planner) Build(text string, opts ...BuildOption) Plan {
	var opt buildOptions
	for _, fn := range opts {
		if fn != nil {
			fn(&opt)
		}
	}

	norm := preprocessQuery(text)
	plan := Plan{
		OriginalQuery: text,
		Normalized:    norm,
	}
	if norm == "" {
		return plan
	}

	cleaned := normalize.StripQuestionWords(norm)
	if cleaned == "" {
		cleaned = norm
	}

	lang := opt.lang
	if !opt.hasLang || lang == normalize.LangUnknown {
		if normalize.HasChinese(cleaned) {
			lang = normalize.LangZH
		} else {
			lang = normalize.DetectLanguage(cleaned)
			if lang == normalize.LangUnknown {
				lang = normalize.LangEN
			}
		}
	}
	plan.Language = lang

	useSyns := p.syn != nil && !opt.disableSynonyms
	if lang == normalize.LangZH {
		return p.buildZH(plan, norm, cleaned, opt, useSyns)
	}
	return p.buildEN(plan, norm, cleaned, opt, useSyns)
}

func (p *Planner) buildEN(plan Plan, preStop, cleaned string, opt buildOptions, useSyns bool) Plan {
	tks := p.segment(cleaned, opt.stemmerLang)
	if len(tks) == 0 {
		tks = strings.Fields(preStop)
	}
	if len(tks) == 0 {
		return plan
	}

	tws := p.calc.WeightsWithLanguage(tks, false, opt.stemmerLang)

	type rawItem struct {
		text   string
		weight float64
	}
	var items []rawItem
	for _, tw := range tws {
		tk := cleanENToken(tw.Text)
		if tk == "" || !hasWordRune(tk) {
			continue
		}
		items = append(items, rawItem{text: tk, weight: tw.Weight})
	}

	// Fallback if stopword/short-token filtering stripped everything.
	if len(items) == 0 {
		fallback := strings.Fields(cleaned)
		if len(fallback) == 0 {
			fallback = strings.Fields(preStop)
		}
		for _, f := range fallback {
			f = cleanSpaceAndQuotes(f)
			if f != "" && hasWordRune(f) {
				items = append(items, rawItem{text: f, weight: 1.0})
			}
		}
	}
	if len(items) == 0 {
		return plan
	}

	if len(items) > p.maxTermsPerClause {
		items = items[:p.maxTermsPerClause]
	}

	kw := newKeywordCollector(p.maxKeywords)
	for _, f := range tks {
		kw.add(f)
	}

	clauseTerms := make([]WeightedTerm, 0, len(items))
	queryTerms := make([]weight.Term, 0, len(items))
	for _, it := range items {
		var syns []string
		if useSyns {
			rawSyns := p.syn.Lookup(it.text, p.maxSynonyms)
			synSeen := make(map[string]struct{}, len(rawSyns))
			for _, rs := range rawSyns {
				parts := p.segment(rs, opt.stemmerLang)
				joined := strings.Join(parts, " ")
				if joined == "" {
					joined = rs
				}
				cs := cleanSpaceAndQuotes(joined)
				if cs == "" || cs == it.text || !hasWordRune(cs) {
					continue
				}
				if _, dup := synSeen[cs]; dup {
					continue
				}
				synSeen[cs] = struct{}{}
				syns = append(syns, cs)
				kw.add(cs)
			}
		}
		wt := WeightedTerm{
			Text:   it.text,
			Weight: it.weight,
		}
		if len(syns) > 0 {
			wt.Synonyms = syns
			wt.SynonymBoost = 0.25
		}
		clauseTerms = append(clauseTerms, wt)
		queryTerms = append(queryTerms, weight.Term{Text: it.text, Weight: it.weight})
	}

	var proximities []ProximityPhrase
	for i := 1; i < len(clauseTerms); i++ {
		left := clauseTerms[i-1]
		right := clauseTerms[i]
		if left.Text == "" || right.Text == "" {
			continue
		}
		proximities = append(proximities, ProximityPhrase{
			Tokens: []string{left.Text, right.Text},
			Slop:   0,
			Boost:  max(left.Weight, right.Weight) * 2.0,
		})
	}

	plan.Clauses = []Clause{
		{
			Text:        strings.TrimSpace(cleaned),
			Terms:       clauseTerms,
			Proximities: proximities,
		},
	}
	plan.QueryTerms = normalizeTermsL1(queryTerms)
	plan.Keywords = kw.list()
	if opt.hasMinMatch {
		plan.MinMatch = opt.minMatch
	} else {
		plan.MinMatch = 0
	}
	return plan
}

func (p *Planner) buildZH(plan Plan, preStop, cleaned string, opt buildOptions, useSyns bool) Plan {
	segments := p.calc.Split(cleaned)
	if len(segments) == 0 && preStop != "" {
		segments = p.calc.Split(preStop)
	}
	if len(segments) > p.maxClauses {
		segments = segments[:p.maxClauses]
	}

	kw := newKeywordCollector(p.maxKeywords)
	var clauses []Clause
	var orderedQueryTerms []weight.Term

	for _, seg := range segments {
		seg = strings.TrimSpace(seg)
		if seg == "" {
			continue
		}
		kw.add(seg)

		twts := p.calc.WeightsWithLanguage([]string{seg}, true, opt.stemmerLang)
		if len(twts) == 0 {
			continue
		}

		// Record raw weighted terms in appearance order for QueryTerms (bigrams).
		for _, tw := range twts {
			if clean := cleanSpaceAndQuotes(tw.Text); clean != "" {
				orderedQueryTerms = append(orderedQueryTerms, weight.Term{Text: clean, Weight: tw.Weight})
			}
		}

		// Segment-level synonyms.
		var clauseSyns []string
		if useSyns {
			rawSegSyns := p.syn.Lookup(seg, p.maxSynonyms)
			clauseSynSeen := make(map[string]struct{}, len(rawSegSyns))
			for _, rs := range rawSegSyns {
				kw.add(rs)
				toks := p.segment(rs, opt.stemmerLang)
				cs := cleanSpaceAndQuotes(strings.Join(toks, " "))
				if cs == "" {
					continue
				}
				if _, dup := clauseSynSeen[cs]; dup {
					continue
				}
				clauseSynSeen[cs] = struct{}{}
				clauseSyns = append(clauseSyns, cs)
			}
		}

		// Sort a copy by weight descending while keeping deterministic tie order.
		type rankedTerm struct {
			idx int
			wt  weight.Term
		}
		ranked := make([]rankedTerm, len(twts))
		for i, tw := range twts {
			ranked[i] = rankedTerm{idx: i, wt: tw}
		}
		sort.SliceStable(ranked, func(i, j int) bool {
			return ranked[i].wt.Weight > ranked[j].wt.Weight
		})
		if len(ranked) > p.maxTermsPerClause {
			ranked = ranked[:p.maxTermsPerClause]
		}

		clauseTerms := make([]WeightedTerm, 0, len(ranked))
		for _, item := range ranked {
			rawTerm := item.wt.Text
			cleanTm := cleanSpaceAndQuotes(rawTerm)
			if cleanTm == "" || !hasWordRune(cleanTm) {
				continue
			}

			var fgTokens []string
			if needFineGrained(cleanTm) {
				rawFG := p.fineGrained([]string{cleanTm}, opt.stemmerLang)
				fgSeen := make(map[string]struct{}, len(rawFG))
				for _, m := range rawFG {
					m = reFinePunct.ReplaceAllString(m, "")
					m = cleanSpaceAndQuotes(m)
					if utf8.RuneCountInString(m) <= 1 || m == cleanTm || !hasWordRune(m) {
						continue
					}
					if _, dup := fgSeen[m]; dup {
						continue
					}
					fgSeen[m] = struct{}{}
					fgTokens = append(fgTokens, m)
				}
			}

			kw.add(cleanTm)
			for _, sub := range fgTokens {
				kw.add(sub)
			}

			var termSyns []string
			if useSyns {
				rawTermSyns := p.syn.Lookup(rawTerm, p.maxSynonyms)
				if len(rawTermSyns) == 0 && cleanTm != rawTerm {
					rawTermSyns = p.syn.Lookup(cleanTm, p.maxSynonyms)
				}
				tsSeen := make(map[string]struct{}, len(rawTermSyns))
				for _, rs := range rawTermSyns {
					kw.add(rs)
					fg := p.fineGrained([]string{rs}, opt.stemmerLang)
					if len(fg) == 0 {
						fg = p.segment(rs, opt.stemmerLang)
					}
					cs := cleanSpaceAndQuotes(strings.Join(fg, " "))
					if cs == "" || cs == cleanTm {
						continue
					}
					if _, dup := tsSeen[cs]; dup {
						continue
					}
					tsSeen[cs] = struct{}{}
					termSyns = append(termSyns, cs)
				}
			}

			wt := WeightedTerm{
				Text:   cleanTm,
				Weight: item.wt.Weight,
			}
			if len(termSyns) > 0 {
				wt.Synonyms = termSyns
				wt.SynonymBoost = 0.2
			}
			if len(fgTokens) > 0 {
				wt.FineGrained = fgTokens
				if len(fgTokens) >= 2 {
					wt.FineGrainedSlop = 2
					wt.FineGrainedBoost = 0.5
				}
			}
			clauseTerms = append(clauseTerms, wt)
		}

		if len(clauseTerms) == 0 {
			continue
		}

		clause := Clause{
			Text:  seg,
			Terms: clauseTerms,
		}
		if len(twts) > 1 {
			segTks := cleanTokens(p.segment(seg, opt.stemmerLang))
			if len(segTks) >= 2 {
				clause.Proximities = []ProximityPhrase{
					{
						Tokens: segTks,
						Slop:   2,
						Boost:  1.5,
					},
				}
			}
		}
		if len(clauseSyns) > 0 {
			clause.Synonyms = clauseSyns
			clause.SelfBoost = 5.0
			clause.SynonymBoost = 0.7
		}
		clauses = append(clauses, clause)
	}

	// Fallback when all segments were stripped (e.g. stopwords-only input).
	if len(clauses) == 0 && preStop != "" {
		fields := cleanTokens(strings.Fields(preStop))
		if len(fields) > 0 {
			terms := make([]WeightedTerm, 0, len(fields))
			orderedQueryTerms = make([]weight.Term, 0, len(fields))
			w := 1.0 / float64(len(fields))
			for _, f := range fields {
				terms = append(terms, WeightedTerm{Text: f, Weight: w})
				orderedQueryTerms = append(orderedQueryTerms, weight.Term{Text: f, Weight: w})
				kw.add(f)
			}
			clauses = append(clauses, Clause{Text: preStop, Terms: terms})
		}
	}

	plan.Clauses = clauses
	plan.QueryTerms = normalizeTermsL1(orderedQueryTerms)
	plan.Keywords = kw.list()
	if opt.hasMinMatch {
		plan.MinMatch = opt.minMatch
	} else if len(clauses) > 0 {
		plan.MinMatch = p.defaultMinMatch
	}
	return plan
}

// BuildParagraph builds a weighted query plan from a longer paragraph and
// optional extra keywords, selecting up to topN highest-weight terms (defaults
// to 30 when topN <= 0).
func (p *Planner) BuildParagraph(text string, extraKeywords []string, topN int) Plan {
	if topN <= 0 {
		topN = defaultParagraphTopN
	}
	norm := preprocessQuery(text)
	lang := normalize.DetectLanguage(norm)
	if normalize.HasChinese(norm) {
		lang = normalize.LangZH
	} else if lang == normalize.LangUnknown {
		lang = normalize.LangEN
	}

	plan := Plan{
		OriginalQuery: text,
		Normalized:    norm,
		Language:      lang,
	}

	kw := newKeywordCollector(p.maxKeywords)
	var terms []WeightedTerm
	seenTerm := make(map[string]struct{})

	for _, k := range extraKeywords {
		ck := cleanSpaceAndQuotes(k)
		if ck == "" || !hasWordRune(ck) {
			continue
		}
		if _, dup := seenTerm[ck]; dup {
			continue
		}
		seenTerm[ck] = struct{}{}
		kw.add(ck)
		terms = append(terms, WeightedTerm{Text: ck, Weight: 1.0})
	}

	var wts []weight.Term
	if norm != "" {
		wts = p.calc.Weights([]string{norm}, true)
	}
	if len(wts) > 0 {
		sorted := make([]weight.Term, len(wts))
		copy(sorted, wts)
		sort.SliceStable(sorted, func(i, j int) bool {
			return sorted[i].Weight > sorted[j].Weight
		})
		if len(sorted) > topN {
			sorted = sorted[:topN]
		}
		for _, tw := range sorted {
			ck := cleanSpaceAndQuotes(tw.Text)
			if ck == "" || !hasWordRune(ck) {
				continue
			}
			if _, dup := seenTerm[ck]; dup {
				continue
			}
			seenTerm[ck] = struct{}{}
			kw.add(ck)

			var syns []string
			if p.syn != nil {
				for _, s := range p.syn.Lookup(ck, p.maxSynonyms) {
					fg := p.fineGrained([]string{s}, "")
					if len(fg) == 0 {
						fg = p.segment(s, "")
					}
					cs := cleanSpaceAndQuotes(strings.Join(fg, " "))
					if cs != "" && cs != ck {
						syns = appendUniqueString(syns, cs)
					}
				}
			}
			wt := WeightedTerm{Text: ck, Weight: tw.Weight}
			if len(syns) > 0 {
				wt.Synonyms = syns
				wt.SynonymBoost = 0.2
			}
			terms = append(terms, wt)
		}
	}

	if len(terms) == 0 {
		return plan
	}

	qTerms := make([]weight.Term, len(terms))
	for i, tm := range terms {
		qTerms[i] = weight.Term{Text: tm.Text, Weight: tm.Weight}
	}
	plan.Clauses = []Clause{{Text: norm, Terms: terms}}
	plan.QueryTerms = normalizeTermsL1(qTerms)
	plan.Keywords = kw.list()
	if len(terms) >= 10 {
		plan.MinMatch = 0.3
	}
	return plan
}

func (p *Planner) segment(text, lang string) []string {
	if lang != "" && p.langTok != nil {
		return p.langTok.SegmentStringsWithLanguage(text, lang)
	}
	return p.tok.SegmentStrings(text)
}

func (p *Planner) fineGrained(tokens []string, lang string) []string {
	if len(tokens) == 0 {
		return nil
	}
	if lang != "" && p.langTok != nil {
		return p.langTok.FineGrainedWithLanguage(tokens, lang)
	}
	return p.tok.FineGrained(tokens)
}

func preprocessQuery(txt string) string {
	s := normalize.AddSpaceBetweenEngZh(txt)
	s = strings.ToLower(s)
	s = normalize.FullToHalf(s)
	s = normalize.TradToSimp(s)
	s = reQueryPunct.ReplaceAllString(s, " ")
	s = reSpaceRun.ReplaceAllString(s, " ")
	return strings.TrimSpace(s)
}

func needFineGrained(tk string) bool {
	if utf8.RuneCountInString(tk) < 3 {
		return false
	}
	return !reSimpleToken.MatchString(tk)
}

func cleanENToken(tk string) string {
	tk = reCleanQuote.ReplaceAllString(tk, " ")
	tk = strings.TrimSpace(tk)
	if reSingleAlnum.MatchString(tk) {
		return ""
	}
	tk = reLeadSign.ReplaceAllString(tk, "")
	return strings.TrimSpace(reSpaceRun.ReplaceAllString(tk, " "))
}

func cleanSpaceAndQuotes(s string) string {
	s = strings.ReplaceAll(s, "'", "")
	s = strings.ReplaceAll(s, `"`, "")
	s = strings.ReplaceAll(s, `\`, "")
	return strings.TrimSpace(reSpaceRun.ReplaceAllString(s, " "))
}

func cleanTokens(tokens []string) []string {
	var out []string
	for _, tk := range tokens {
		c := cleanSpaceAndQuotes(tk)
		if c != "" && hasWordRune(c) {
			out = append(out, c)
		}
	}
	return out
}

func hasWordRune(s string) bool {
	for _, r := range s {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			return true
		}
	}
	return false
}

func normalizeTermsL1(terms []weight.Term) []weight.Term {
	if len(terms) == 0 {
		return nil
	}
	var sum float64
	for _, t := range terms {
		sum += t.Weight
	}
	out := make([]weight.Term, len(terms))
	copy(out, terms)
	if sum > 0 {
		inv := 1.0 / sum
		for i := range out {
			out[i].Weight *= inv
		}
	}
	return out
}

func clampUnit(v float64) float64 {
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}

func appendUniqueString(slice []string, s string) []string {
	for _, existing := range slice {
		if existing == s {
			return slice
		}
	}
	return append(slice, s)
}

type keywordCollector struct {
	limit int
	seen  map[string]struct{}
	items []string
}

func newKeywordCollector(limit int) *keywordCollector {
	return &keywordCollector{
		limit: limit,
		seen:  make(map[string]struct{}),
	}
}

func (k *keywordCollector) add(s string) {
	if len(k.items) >= k.limit {
		return
	}
	cleaned := cleanSpaceAndQuotes(s)
	if cleaned == "" {
		return
	}
	if _, dup := k.seen[cleaned]; dup {
		return
	}
	k.seen[cleaned] = struct{}{}
	k.items = append(k.items, cleaned)
}

func (k *keywordCollector) list() []string {
	if len(k.items) == 0 {
		return nil
	}
	out := make([]string, len(k.items))
	copy(out, k.items)
	return out
}
