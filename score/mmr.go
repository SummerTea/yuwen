package score

// MMR performs Maximal Marginal Relevance diversity selection over doc
// embeddings using cosine relevance against query. It returns selected indices
// into docs of length up to topK (all docs when topK < 0).
func MMR[T Float](query []T, docs [][]T, lambda float64, topK int) []int {
	if len(docs) == 0 || topK == 0 {
		return nil
	}
	relevance := BatchCosine(query, docs)
	return MMRWithScores(relevance, docs, lambda, topK)
}

// MMRWithScores performs Maximal Marginal Relevance selection using caller-provided
// relevance scores and doc embeddings for inter-document similarity.
func MMRWithScores[T Float](relevance []float64, docs [][]T, lambda float64, topK int) []int {
	n := min(len(relevance), len(docs))
	if n == 0 || topK == 0 {
		return nil
	}
	if topK < 0 || topK > n {
		topK = n
	}
	if lambda < 0 {
		lambda = 0
	} else if lambda > 1 {
		lambda = 1
	}

	selected := make([]int, 0, topK)
	isSelected := make([]bool, n)
	maxSim := make([]float64, n)

	// Pick the highest relevance document first (smallest index on tie).
	first := 0
	for i := 1; i < n; i++ {
		if relevance[i] > relevance[first] {
			first = i
		}
	}
	selected = append(selected, first)
	isSelected[first] = true
	lastChosen := first

	for len(selected) < topK {
		bestIdx := -1
		bestScore := 0.0

		for cand := 0; cand < n; cand++ {
			if isSelected[cand] {
				continue
			}
			sim := Cosine(docs[cand], docs[lastChosen])
			if len(selected) == 1 || sim > maxSim[cand] {
				maxSim[cand] = sim
			}

			mmrScore := lambda*relevance[cand] - (1.0-lambda)*maxSim[cand]
			if bestIdx == -1 || mmrScore > bestScore {
				bestIdx = cand
				bestScore = mmrScore
			}
		}
		if bestIdx == -1 {
			break
		}
		selected = append(selected, bestIdx)
		isSelected[bestIdx] = true
		lastChosen = bestIdx
	}

	return selected
}
