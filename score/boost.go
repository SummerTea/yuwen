package score

import (
	"math"
	"sort"
	"time"
)

// DecayMode selects how [TimeDecay] combines exponential recency decay with the
// base relevance score.
type DecayMode uint8

const (
	// DecayMultiplicative computes base + base*factor*decay.
	DecayMultiplicative DecayMode = iota
	// DecayAdditive computes base + factor*decay.
	DecayAdditive
)

// TimeDecayConfig configures [TimeDecay].
type TimeDecayConfig struct {
	Factor   float64
	HalfLife time.Duration
	Mode     DecayMode
}

// TimeDecay applies exponential recency decay based on explicit document age.
// Negative age is clamped to 0; non-positive HalfLife leaves base unchanged.
func TimeDecay(base float64, age time.Duration, cfg TimeDecayConfig) float64 {
	if cfg.HalfLife <= 0 || cfg.Factor == 0 {
		return base
	}
	if age < 0 {
		age = 0
	}
	decay := math.Exp(-math.Ln2 * float64(age) / float64(cfg.HalfLife))
	if cfg.Mode == DecayAdditive {
		return base + cfg.Factor*decay
	}
	return base + base*cfg.Factor*decay
}

// PageRankBoost boosts base score multiplicatively using normalized pageRank
// clamped to [0, 1]. Non-positive factor leaves base unchanged.
func PageRankBoost(base, pageRank, factor float64) float64 {
	if factor <= 0 {
		return base
	}
	if pageRank <= 0 {
		return base
	}
	if pageRank > 1 {
		pageRank = 1
	}
	return base + base*factor*pageRank
}

// TagSimilarity computes deterministic cosine similarity between weighted query
// and document tag maps. Returns 0 when either map is empty or has zero norm.
func TagSimilarity(queryTags, docTags map[string]float64) float64 {
	if len(queryTags) == 0 || len(docTags) == 0 {
		return 0
	}

	qKeys := make([]string, 0, len(queryTags))
	for k := range queryTags {
		qKeys = append(qKeys, k)
	}
	sort.Strings(qKeys)

	dKeys := make([]string, 0, len(docTags))
	for k := range docTags {
		dKeys = append(dKeys, k)
	}
	sort.Strings(dKeys)

	qSq := make([]float64, len(qKeys))
	dotBuf := make([]float64, 0, min(len(qKeys), len(dKeys)))
	for i, k := range qKeys {
		qw := queryTags[k]
		qSq[i] = qw * qw
		if dw, ok := docTags[k]; ok {
			dotBuf = append(dotBuf, qw*dw)
		}
	}

	dSq := make([]float64, len(dKeys))
	for i, k := range dKeys {
		dw := docTags[k]
		dSq[i] = dw * dw
	}

	normQ := pairwiseSum(qSq)
	normD := pairwiseSum(dSq)
	if normQ <= 0 || normD <= 0 || len(dotBuf) == 0 {
		return 0
	}
	denom := math.Sqrt(normQ) * math.Sqrt(normD)
	if denom == 0 {
		return 0
	}
	res := pairwiseSum(dotBuf) / denom
	if res > 1.0 {
		return 1.0
	}
	if res < -1.0 {
		return -1.0
	}
	return res
}
