package score

import "math"

// Float constrains vector element types supported by vector similarity and MMR.
type Float interface {
	~float32 | ~float64
}

// Cosine computes the cosine similarity between equal-length vectors a and b.
// It uses pairwise summation in float64 for numerical stability and returns 0
// when inputs are empty, mismatched in length, or have zero/invalid norm.
func Cosine[T Float](a, b []T) float64 {
	if len(a) == 0 || len(a) != len(b) {
		return 0
	}
	dotBuf := make([]float64, len(a))
	aBuf := make([]float64, len(a))
	bBuf := make([]float64, len(a))
	for i := range a {
		ai := float64(a[i])
		bi := float64(b[i])
		dotBuf[i] = ai * bi
		aBuf[i] = ai * ai
		bBuf[i] = bi * bi
	}
	normA := pairwiseSum(aBuf)
	normB := pairwiseSum(bBuf)
	if normA <= 0 || normB <= 0 || math.IsNaN(normA) || math.IsNaN(normB) {
		return 0
	}
	denom := math.Sqrt(normA) * math.Sqrt(normB)
	if denom == 0 || math.IsNaN(denom) || math.IsInf(denom, 0) {
		return 0
	}
	dot := pairwiseSum(dotBuf)
	if math.IsNaN(dot) {
		return 0
	}
	res := dot / denom
	if res > 1.0 {
		return 1.0
	}
	if res < -1.0 {
		return -1.0
	}
	return res
}

// BatchCosine computes cosine similarity between query and each document vector
// in docs, precomputing the query norm once. Returns nil when docs is empty.
func BatchCosine[T Float](query []T, docs [][]T) []float64 {
	if len(docs) == 0 {
		return nil
	}
	out := make([]float64, len(docs))
	if len(query) == 0 {
		return out
	}

	qFloat := make([]float64, len(query))
	qSq := make([]float64, len(query))
	for i, v := range query {
		fv := float64(v)
		qFloat[i] = fv
		qSq[i] = fv * fv
	}
	normQ := pairwiseSum(qSq)
	if normQ <= 0 || math.IsNaN(normQ) || math.IsInf(normQ, 0) {
		return out
	}
	sqrtQ := math.Sqrt(normQ)

	dotBuf := make([]float64, len(query))
	dSq := make([]float64, len(query))
	for idx, doc := range docs {
		if len(doc) != len(query) {
			continue
		}
		for i, dv := range doc {
			fd := float64(dv)
			dotBuf[i] = qFloat[i] * fd
			dSq[i] = fd * fd
		}
		normD := pairwiseSum(dSq)
		if normD <= 0 || math.IsNaN(normD) || math.IsInf(normD, 0) {
			continue
		}
		res := pairwiseSum(dotBuf) / (sqrtQ * math.Sqrt(normD))
		if math.IsNaN(res) {
			continue
		}
		if res > 1.0 {
			res = 1.0
		} else if res < -1.0 {
			res = -1.0
		}
		out[idx] = res
	}
	return out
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
