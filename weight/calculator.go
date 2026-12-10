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
// Modified/derived for github.com/SummerTea/yuwen (package weight) from
// RAGFlow internal/service/nlp/term_weight.go.

package weight

import (
	"math"
	"regexp"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/SummerTea/yuwen/normalize"
)

const maxFineGrainedDepth = 4

var (
	rePretokenDigit  = regexp.MustCompile(`^[0-9]$`)
	rePretokenPunct  = regexp.MustCompile(`^[~—\t @#%!<>,\.\?":;'\{\}\[\]_=\(\)\|，。？》•●○↓《；‘’：“”【¥ 】…￥！、·（）×` + "`" + `&/「」\\]`)
	reShortAlnum     = regexp.MustCompile(`^[0-9a-z]{1,2}$`)
	reLeadingAlnum   = regexp.MustCompile(`^[0-9a-zA-Z]`)
	reSpaceRun       = regexp.MustCompile(`[ \t]+`)
	reEndsWithLetter = regexp.MustCompile(`.*[a-zA-Z]$`)
	reNumLike        = regexp.MustCompile(`^[0-9,.]{2,}$`)
	reShortLetters   = regexp.MustCompile(`^[a-z]{1,2}$`)
	reNumSpace       = regexp.MustCompile(`^[0-9. -]{2,}$`)
	reTagNumeric     = regexp.MustCompile(`^[0-9-]+`)
)

// Tokenizer is the minimal consumer-side interface required by Calculator.
// *tokenize.Segmenter implements both Tokenizer and LanguageTokenizer directly.
type Tokenizer interface {
	SegmentStrings(text string) []string
	FineGrained(tokens []string) []string
	Lookup(term string) (freq int, pos string, ok bool)
}

// LanguageTokenizer is an optional extension of Tokenizer for callers that
// support per-call Snowball stemmer languages.
type LanguageTokenizer interface {
	Tokenizer
	SegmentStringsWithLanguage(text, language string) []string
	FineGrainedWithLanguage(tokens []string, language string) []string
}

// Term pairs a token string with its normalized importance weight.
type Term struct {
	Text   string  `json:"text"`
	Weight float64 `json:"weight"`
}

// Config configures a [Calculator].
type Config struct {
	Tokenizer          Tokenizer          // Required tokenizer implementation
	DisableDefaultNER  bool               // If true, omit embedded ner.json
	DisableDefaultStop bool               // If true, omit embedded stopwords.json
	NER                map[string]string  // Additional or overriding named-entity mappings
	NERWeights         map[string]float64 // Weight multiplier overrides by entity type
	StopWords          []string           // Additional stopwords
	DocFreq            map[string]int     // Optional corpus document-frequency table
	EnableSurname      bool               // Boost recognized Chinese personal names via surname heuristics
}

// CalculatorOverlay describes immutable additions and removals applied via
// [Calculator.WithOverlay].
type CalculatorOverlay struct {
	AddNER          map[string]string
	RemoveNER       []string
	AddStopWords    []string
	RemoveStopWords []string
	AddDocFreq      map[string]int
	RemoveDocFreq   []string
}

// Calculator computes term weights and extracts weighted keywords.
// A Calculator is immutable after construction and safe for concurrent use.
type Calculator struct {
	tok           Tokenizer
	langTok       LanguageTokenizer
	stopWords     map[string]struct{}
	ne            map[string]string
	neLower       map[string]string
	nerWeights    map[string]float64
	df            map[string]int
	enableSurname bool
}

func defaultNERWeights() map[string]float64 {
	return map[string]float64{
		"toxic":      2.0,
		"func":       1.0,
		"corp":       3.0,
		"loca":       3.0,
		"sch":        3.0,
		"stock":      3.0,
		"firstnm":    1.0,
		"product":    2.0,
		"regulation": 2.0,
		"code":       2.0,
	}
}

// NewCalculator constructs an immutable Calculator from cfg.
func NewCalculator(cfg Config) (*Calculator, error) {
	if cfg.Tokenizer == nil {
		return nil, ErrNilTokenizer
	}

	stopWords := make(map[string]struct{})
	if !cfg.DisableDefaultStop {
		defStop, err := loadDefaultStopWords()
		if err != nil {
			return nil, err
		}
		for k := range defStop {
			stopWords[k] = struct{}{}
		}
	}
	for _, w := range cfg.StopWords {
		w = strings.TrimSpace(w)
		if w != "" {
			stopWords[w] = struct{}{}
		}
	}

	ne := make(map[string]string)
	if !cfg.DisableDefaultNER {
		defNER, err := loadDefaultNER()
		if err != nil {
			return nil, err
		}
		for k, v := range defNER {
			if k != "" && v != "" {
				ne[k] = v
			}
		}
	}
	for k, v := range cfg.NER {
		if k != "" && v != "" {
			ne[k] = v
		}
	}

	weights := defaultNERWeights()
	for k, v := range cfg.NERWeights {
		if k != "" {
			weights[k] = v
		}
	}

	df := make(map[string]int, len(cfg.DocFreq))
	for k, v := range cfg.DocFreq {
		if k != "" && v > 0 {
			df[k] = v
		}
	}

	var langTok LanguageTokenizer
	if lt, ok := cfg.Tokenizer.(LanguageTokenizer); ok {
		langTok = lt
	}

	return &Calculator{
		tok:           cfg.Tokenizer,
		langTok:       langTok,
		stopWords:     stopWords,
		ne:            ne,
		neLower:       buildLowerNER(ne),
		nerWeights:    weights,
		df:            df,
		enableSurname: cfg.EnableSurname,
	}, nil
}

func buildLowerNER(ne map[string]string) map[string]string {
	keys := make([]string, 0, len(ne))
	for k := range ne {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	out := make(map[string]string, len(keys))
	for _, k := range keys {
		out[strings.ToLower(k)] = ne[k]
	}
	return out
}

// WithOverlay returns a new Calculator with the overlay applied, sharing the
// underlying Tokenizer while leaving the receiver unchanged.
func (c *Calculator) WithOverlay(ov CalculatorOverlay) *Calculator {
	stopWords := make(map[string]struct{}, len(c.stopWords)+len(ov.AddStopWords))
	for k := range c.stopWords {
		stopWords[k] = struct{}{}
	}
	for _, w := range ov.RemoveStopWords {
		delete(stopWords, strings.TrimSpace(w))
	}
	for _, w := range ov.AddStopWords {
		w = strings.TrimSpace(w)
		if w != "" {
			stopWords[w] = struct{}{}
		}
	}

	ne := make(map[string]string, len(c.ne)+len(ov.AddNER))
	for k, v := range c.ne {
		ne[k] = v
	}
	for _, k := range ov.RemoveNER {
		delete(ne, k)
	}
	for k, v := range ov.AddNER {
		if k == "" {
			continue
		}
		if v == "" {
			delete(ne, k)
		} else {
			ne[k] = v
		}
	}

	df := make(map[string]int, len(c.df)+len(ov.AddDocFreq))
	for k, v := range c.df {
		df[k] = v
	}
	for _, k := range ov.RemoveDocFreq {
		delete(df, k)
	}
	for k, v := range ov.AddDocFreq {
		if k != "" && v > 0 {
			df[k] = v
		}
	}

	weights := make(map[string]float64, len(c.nerWeights))
	for k, v := range c.nerWeights {
		weights[k] = v
	}

	return &Calculator{
		tok:           c.tok,
		langTok:       c.langTok,
		stopWords:     stopWords,
		ne:            ne,
		neLower:       buildLowerNER(ne),
		nerWeights:    weights,
		df:            df,
		enableSurname: c.enableSurname,
	}
}

func (c *Calculator) segment(text, lang string) []string {
	if lang != "" && c.langTok != nil {
		return c.langTok.SegmentStringsWithLanguage(text, lang)
	}
	return c.tok.SegmentStrings(text)
}

func (c *Calculator) fineGrained(tokens []string, lang string) []string {
	if len(tokens) == 0 {
		return nil
	}
	if lang != "" && c.langTok != nil {
		return c.langTok.FineGrainedWithLanguage(tokens, lang)
	}
	return c.tok.FineGrained(tokens)
}

// NER returns the named-entity label for term, or "" if none is registered.
func (c *Calculator) NER(term string) string {
	if term == "" || len(c.ne) == 0 {
		return ""
	}
	if label, ok := c.ne[term]; ok {
		return label
	}
	return c.neLower[strings.ToLower(term)]
}

// IsStopWord reports whether term is in the configured stopword set.
func (c *Calculator) IsStopWord(term string) bool {
	_, ok := c.stopWords[term]
	return ok
}

// Pretoken segments text and filters stopwords, single ASCII digits (when
// keepSingleDigit is false), and punctuation-prefixed tokens.
func (c *Calculator) Pretoken(text string, keepSingleDigit, filterStopWords bool) []string {
	return c.PretokenWithLanguage(text, keepSingleDigit, filterStopWords, "")
}

// PretokenWithLanguage behaves like Pretoken using lang if supported by the
// underlying Tokenizer.
func (c *Calculator) PretokenWithLanguage(text string, keepSingleDigit, filterStopWords bool, lang string) []string {
	if text == "" {
		return nil
	}
	raw := c.segment(text, lang)
	if len(raw) == 0 {
		return nil
	}

	out := make([]string, 0, len(raw))
	for _, tk := range raw {
		if tk == "" {
			continue
		}
		if filterStopWords {
			if _, isStop := c.stopWords[tk]; isStop {
				continue
			}
		}
		if !keepSingleDigit && rePretokenDigit.MatchString(tk) {
			continue
		}
		if rePretokenPunct.MatchString(tk) {
			continue
		}
		if tk != "#" {
			out = append(out, tk)
		}
	}
	return out
}

// TokenMerge merges consecutive short non-stopword tokens into compact phrases
// (groups of 2..4 short tokens joined by space; runs of 5+ split into pairs).
func (c *Calculator) TokenMerge(tokens []string) []string {
	if len(tokens) == 0 {
		return nil
	}
	isOneTerm := func(t string) bool {
		if utf8.RuneCountInString(t) == 1 {
			return true
		}
		return reShortAlnum.MatchString(t)
	}

	res := make([]string, 0, len(tokens))
	i := 0
	for i < len(tokens) {
		if i == 0 && len(tokens) > 1 && isOneTerm(tokens[i]) {
			if utf8.RuneCountInString(tokens[i+1]) > 1 && !reLeadingAlnum.MatchString(tokens[i+1]) {
				res = append(res, tokens[0]+" "+tokens[1])
				i = 2
				continue
			}
		}

		j := i
		for j < len(tokens) && tokens[j] != "" {
			if _, isStop := c.stopWords[tokens[j]]; isStop {
				break
			}
			if !isOneTerm(tokens[j]) {
				break
			}
			j++
		}

		if j-i > 1 {
			if j-i < 5 {
				res = append(res, strings.Join(tokens[i:j], " "))
			} else {
				for k := i; k < j; k += 2 {
					if k+1 < j {
						res = append(res, tokens[k]+" "+tokens[k+1])
					} else {
						res = append(res, tokens[k])
					}
				}
			}
			i = j
		} else {
			if tokens[i] != "" {
				res = append(res, tokens[i])
			}
			i++
		}
	}

	out := res[:0]
	for _, t := range res {
		if t != "" {
			out = append(out, t)
		}
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

// Split splits text on horizontal whitespace and merges consecutive English
// letter-ending tokens into single spans unless either token has NER label "func".
func (c *Calculator) Split(text string) []string {
	cleaned := strings.TrimSpace(reSpaceRun.ReplaceAllString(text, " "))
	if cleaned == "" {
		return nil
	}

	fields := strings.Split(cleaned, " ")
	tks := make([]string, 0, len(fields))
	for _, t := range fields {
		t = strings.TrimSpace(t)
		if t == "" {
			continue
		}
		if len(tks) > 0 {
			prev := tks[len(tks)-1]
			if reEndsWithLetter.MatchString(prev) &&
				reEndsWithLetter.MatchString(t) &&
				c.NER(prev) != "func" &&
				c.NER(t) != "func" {
				tks[len(tks)-1] = prev + " " + t
				continue
			}
		}
		tks = append(tks, t)
	}
	if len(tks) == 0 {
		return nil
	}
	return tks
}

// Weights calculates L1-normalized term weights for tokens using the tokenizer's
// default stemmer language.
func (c *Calculator) Weights(tokens []string, preprocess bool) []Term {
	return c.WeightsWithLanguage(tokens, preprocess, "")
}

// WeightsWithLanguage calculates L1-normalized term weights using lang for
// tokenization and fine-grained decomposition.
func (c *Calculator) WeightsWithLanguage(tokens []string, preprocess bool, lang string) []Term {
	if len(tokens) == 0 {
		return nil
	}

	type freqTag struct {
		freq int
		tag  string
	}
	lookups := make(map[string]freqTag, len(tokens))
	lookup := func(t string) freqTag {
		if v, ok := lookups[t]; ok {
			return v
		}
		f, pos, _ := c.tok.Lookup(t)
		v := freqTag{freq: f, tag: pos}
		lookups[t] = v
		return v
	}

	nerWeight := func(t string) float64 {
		if reNumLike.MatchString(t) {
			return 2
		}
		if reShortLetters.MatchString(t) {
			return 0.01
		}
		if neType := c.NER(t); neType != "" {
			if w, ok := c.nerWeights[neType]; ok {
				return w
			}
		}
		return 1
	}

	postagWeight := func(t string) float64 {
		tag := lookup(t).tag
		switch tag {
		case "r", "c", "d":
			return 0.3
		case "ns", "nt", "nr":
			return 3
		case "nz":
			return 2.5
		case "n":
			return 2
		}
		if tag != "" && reTagNumeric.MatchString(tag) {
			return 2
		}
		if c.enableSurname && tag == "" && IsChineseSurname(t) {
			return 3
		}
		return 1
	}

	subTokens := func(t string) []string {
		tRunes := utf8.RuneCountInString(t)
		if tRunes < 4 {
			return nil
		}
		fg := c.fineGrained([]string{t}, lang)
		if len(fg) <= 1 {
			return nil
		}
		filtered := make([]string, 0, len(fg))
		for _, sub := range fg {
			subRunes := utf8.RuneCountInString(sub)
			if subRunes > 1 && subRunes < tRunes {
				filtered = append(filtered, sub)
			}
		}
		if len(filtered) <= 1 {
			return nil
		}
		return filtered
	}

	var freq func(t string, depth int) float64
	freq = func(t string, depth int) float64 {
		if reNumSpace.MatchString(t) {
			return 3
		}
		s := lookup(t).freq
		if s == 0 {
			if oov, ok := alphabeticOOVFrequency(t); ok {
				return oov
			}
			if depth < maxFineGrainedDepth {
				if subs := subTokens(t); len(subs) > 1 {
					minVal := freq(subs[0], depth+1)
					for _, sub := range subs[1:] {
						if v := freq(sub, depth+1); v < minVal {
							minVal = v
						}
					}
					return minVal / 6.0
				}
			}
		}
		return math.Max(float64(s), 10)
	}

	var df func(t string, depth int) float64
	df = func(t string, depth int) float64 {
		if reNumSpace.MatchString(t) {
			return 5
		}
		if v, ok := c.df[t]; ok {
			return float64(v) + 3
		}
		if oov, ok := alphabeticOOVFrequency(t); ok {
			return oov
		}
		if depth < maxFineGrainedDepth {
			if subs := subTokens(t); len(subs) > 1 {
				minVal := df(subs[0], depth+1)
				for _, sub := range subs[1:] {
					if v := df(sub, depth+1); v < minVal {
						minVal = v
					}
				}
				return math.Max(3, minVal/6.0)
			}
		}
		return 3
	}

	idf := func(s, n float64) float64 {
		arg := 10 + ((n - s + 0.5) / (s + 0.5))
		if arg < 1 {
			arg = 1
		}
		return math.Log10(arg)
	}

	scoreToken := func(t string) float64 {
		idf1 := idf(freq(t, 0), 1e7)
		idf2 := idf(df(t, 0), 1e9)
		return (0.3*idf1 + 0.7*idf2) * nerWeight(t) * postagWeight(t)
	}

	var expanded []string
	if !preprocess {
		expanded = make([]string, 0, len(tokens))
		for _, t := range tokens {
			if t != "" {
				expanded = append(expanded, t)
			}
		}
	} else {
		for _, tk := range tokens {
			if tk == "" {
				continue
			}
			pt := c.PretokenWithLanguage(tk, true, true, lang)
			merged := c.TokenMerge(pt)
			expanded = append(expanded, merged...)
		}
	}

	if len(expanded) == 0 {
		return nil
	}

	out := make([]Term, len(expanded))
	rawWeights := make([]float64, len(expanded))
	for i, t := range expanded {
		w := scoreToken(t)
		rawWeights[i] = w
		out[i] = Term{Text: t, Weight: w}
	}

	total := pairwiseSum(rawWeights)
	if total > 0 {
		inv := 1.0 / total
		for i := range out {
			out[i].Weight *= inv
		}
	}
	return out
}

// Keywords normalizes text, weights its tokens, aggregates duplicate terms,
// and returns the topN keywords sorted deterministically by descending weight.
// If topN <= 0, all aggregated terms are returned.
func (c *Calculator) Keywords(text string, topN int) []Term {
	trimmed := strings.TrimSpace(text)
	if trimmed == "" {
		return nil
	}
	norm := normalize.TradToSimp(normalize.FullToHalf(trimmed))
	norm = normalize.AddSpaceBetweenEngZh(norm)
	norm = strings.ToLower(norm)

	weighted := c.Weights([]string{norm}, true)
	if len(weighted) == 0 {
		return nil
	}

	merged := make(map[string]float64, len(weighted))
	for _, tw := range weighted {
		merged[tw.Text] += tw.Weight
	}

	out := make([]Term, 0, len(merged))
	for k, w := range merged {
		out = append(out, Term{Text: k, Weight: w})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Weight != out[j].Weight {
			return out[i].Weight > out[j].Weight
		}
		return out[i].Text < out[j].Text
	})

	if topN > 0 && len(out) > topN {
		out = out[:topN]
	}
	return out
}

func alphabeticOOVFrequency(term string) (float64, bool) {
	letterCount := 0
	for _, r := range term {
		if unicode.IsLetter(r) && unicode.In(r, unicode.Latin, unicode.Greek, unicode.Cyrillic) {
			letterCount++
			continue
		}
		if r != ' ' && r != '.' && r != '-' {
			return 0, false
		}
	}
	if letterCount == 0 {
		return 0, false
	}
	exponent := float64(max(0, letterCount-3)) / 2.0
	frequency := math.Round(300.0 / math.Pow(2.0, exponent))
	return math.Max(10.0, frequency), true
}

func pairwiseSum(vals []float64) float64 {
	n := len(vals)
	if n == 0 {
		return 0
	}
	if n <= 32 {
		var sum float64
		for _, v := range vals {
			sum += v
		}
		return sum
	}
	mid := n / 2
	return pairwiseSum(vals[:mid]) + pairwiseSum(vals[mid:])
}
