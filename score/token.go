package score

import (
	"math"
	"sort"

	"github.com/SummerTea/yuwen/query"
	"github.com/SummerTea/yuwen/weight"
)

// WeightedField pairs a document field's token sequence with its relative
// importance weight for multi-field reranking via [TokenScorer.ScoreFields].
type WeightedField struct {
	Tokens []string
	Weight float64
}

// TokenScoreConfig configures unigram and adjacent-bigram weights for [TokenScorer].
// When both UnigramWeight and BigramWeight are <= 0, they default to 0.4 and 0.6.
type TokenScoreConfig struct {
	UnigramWeight float64
	BigramWeight  float64
}

// TokenScorer computes weighted unigram + adjacent-bigram query coverage against
// document token sequences. A TokenScorer is immutable and safe for concurrent
// use after construction.
type TokenScorer struct {
	keys        []string
	weights     []float64
	totalWeight float64
}

const (
	unigramPrefix = "u\x00"
	bigramPrefix  = "b\x00"
)

// NewTokenScorer constructs a TokenScorer from ordered weighted query terms.
func NewTokenScorer(queryTerms []weight.Term, cfg TokenScoreConfig) *TokenScorer {
	if len(queryTerms) == 0 {
		return &TokenScorer{}
	}

	uW := cfg.UnigramWeight
	bW := cfg.BigramWeight
	if uW <= 0 && bW <= 0 {
		uW = 0.4
		bW = 0.6
	} else {
		if uW < 0 {
			uW = 0
		}
		if bW < 0 {
			bW = 0
		}
	}

	features := make(map[string]float64, len(queryTerms)*2)
	for i, qt := range queryTerms {
		if qt.Text == "" {
			continue
		}
		if uW > 0 {
			features[unigramPrefix+qt.Text] += qt.Weight * uW
		}
		if bW > 0 && i+1 < len(queryTerms) && queryTerms[i+1].Text != "" {
			bgKey := bigramKey(qt.Text, queryTerms[i+1].Text)
			features[bgKey] += max(qt.Weight, queryTerms[i+1].Weight) * bW
		}
	}
	if len(features) == 0 {
		return &TokenScorer{}
	}

	keys := make([]string, 0, len(features))
	for k := range features {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	weights := make([]float64, len(keys))
	for i, k := range keys {
		weights[i] = features[k]
	}

	return &TokenScorer{
		keys:        keys,
		weights:     weights,
		totalWeight: pairwiseSum(weights),
	}
}

// NewTokenScorerFromPlan constructs a TokenScorer from plan's ordered weighted
// query terms.
func NewTokenScorerFromPlan(plan query.Plan, cfg TokenScoreConfig) *TokenScorer {
	return NewTokenScorer(plan.QueryTerms, cfg)
}

// Score returns the weighted unigram + adjacent-bigram coverage in [0, 1] of
// docTokens against the query features.
func (s *TokenScorer) Score(docTokens []string) float64 {
	if s == nil || len(s.keys) == 0 || s.totalWeight <= 0 || len(docTokens) == 0 {
		return 0
	}

	docSet := make(map[string]struct{}, len(docTokens)*2)
	for i, tk := range docTokens {
		if tk == "" {
			continue
		}
		docSet[unigramPrefix+tk] = struct{}{}
		if i+1 < len(docTokens) && docTokens[i+1] != "" {
			docSet[bigramKey(tk, docTokens[i+1])] = struct{}{}
		}
	}

	matched := make([]float64, 0, min(len(s.keys), len(docSet)))
	for i, k := range s.keys {
		if _, ok := docSet[k]; ok {
			matched = append(matched, s.weights[i])
		}
	}
	if len(matched) == 0 {
		return 0
	}

	res := pairwiseSum(matched) / s.totalWeight
	if res > 1.0 {
		return 1.0
	}
	if res < 0.0 {
		return 0.0
	}
	return res
}

// ScoreBatch evaluates Score for each document token slice in docs.
func (s *TokenScorer) ScoreBatch(docs [][]string) []float64 {
	if len(docs) == 0 {
		return nil
	}
	out := make([]float64, len(docs))
	for i, doc := range docs {
		out[i] = s.Score(doc)
	}
	return out
}

// ScoreFields computes weighted unigram + adjacent-bigram query coverage in
// [0, 1] across multiple weighted document fields (e.g., title, keywords,
// summary, content).
//
// Each matched query feature receives the normalized weight (field.Weight /
// maxWeight) of the highest-weighted field in which it appears, where maxWeight
// is the maximum positive finite Weight across fields (including empty fields,
// so omitting a high-weight field never inflates a low-weight field's score).
// Adjacent bigrams are extracted strictly within each field so tokens do not
// form artificial bigrams across field boundaries.
//
// A single field reduces identically to [TokenScorer.Score]; equal-weight
// fields reduce to the union of within-field features; adding tokens to any
// field never decreases the score.
func (s *TokenScorer) ScoreFields(fields []WeightedField) float64 {
	if s == nil || len(s.keys) == 0 || s.totalWeight <= 0 || len(fields) == 0 {
		return 0
	}

	maxWeight := 0.0
	totalTokens := 0
	for _, f := range fields {
		if f.Weight <= 0 || math.IsNaN(f.Weight) || math.IsInf(f.Weight, 0) {
			continue
		}
		if f.Weight > maxWeight {
			maxWeight = f.Weight
		}
		totalTokens += len(f.Tokens)
	}
	if maxWeight <= 0 || totalTokens == 0 {
		return 0
	}

	bestFieldWeight := make(map[string]float64, totalTokens*2)
	record := func(key string, w float64) {
		if cur, ok := bestFieldWeight[key]; !ok || w > cur {
			bestFieldWeight[key] = w
		}
	}

	for _, f := range fields {
		if len(f.Tokens) == 0 || f.Weight <= 0 || math.IsNaN(f.Weight) || math.IsInf(f.Weight, 0) {
			continue
		}
		for i, tk := range f.Tokens {
			if tk == "" {
				continue
			}
			record(unigramPrefix+tk, f.Weight)
			if i+1 < len(f.Tokens) && f.Tokens[i+1] != "" {
				record(bigramKey(tk, f.Tokens[i+1]), f.Weight)
			}
		}
	}
	if len(bestFieldWeight) == 0 {
		return 0
	}

	matched := make([]float64, 0, min(len(s.keys), len(bestFieldWeight)))
	invMax := 1.0 / maxWeight
	for i, k := range s.keys {
		if fw, ok := bestFieldWeight[k]; ok {
			matched = append(matched, s.weights[i]*(fw*invMax))
		}
	}
	if len(matched) == 0 {
		return 0
	}

	res := pairwiseSum(matched) / s.totalWeight
	if res > 1.0 {
		return 1.0
	}
	if res < 0.0 {
		return 0.0
	}
	return res
}

// ScoreFieldsBatch evaluates [TokenScorer.ScoreFields] for each multi-field
// document in docs.
func (s *TokenScorer) ScoreFieldsBatch(docs [][]WeightedField) []float64 {
	if len(docs) == 0 {
		return nil
	}
	out := make([]float64, len(docs))
	for i, doc := range docs {
		out[i] = s.ScoreFields(doc)
	}
	return out
}

func bigramKey(left, right string) string {
	return bigramPrefix + left + "\x00" + right
}
