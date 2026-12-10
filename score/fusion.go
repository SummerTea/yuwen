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
// Modified/derived for github.com/SummerTea/yuwen (package score) from
// RAGFlow internal/service/nlp/reranker.go (HybridSimilarity, NormalizeRerankScores).

package score

import (
	"math"
	"slices"
	"sort"
)

// Hybrid combines text and vector relevance scores linearly using textWeight
// and vecWeight. If vecScores is empty or all zero, it gracefully falls back
// to textScores.
func Hybrid(textScores, vecScores []float64, textWeight, vecWeight float64) []float64 {
	if len(textScores) == 0 && len(vecScores) == 0 {
		return nil
	}
	if len(vecScores) == 0 {
		return slices.Clone(textScores)
	}
	if len(textScores) == 0 {
		return slices.Clone(vecScores)
	}

	n := min(len(textScores), len(vecScores))
	allZeroVec := true
	for _, v := range vecScores[:n] {
		if v != 0 {
			allZeroVec = false
			break
		}
	}
	if allZeroVec {
		return slices.Clone(textScores[:n])
	}

	out := make([]float64, n)
	for i := 0; i < n; i++ {
		out[i] = textWeight*textScores[i] + vecWeight*vecScores[i]
	}
	return out
}

// Scored pairs a generic item identifier with its fused score.
type Scored[ID comparable] struct {
	ID    ID
	Score float64
}

// RRF computes Reciprocal Rank Fusion over multiple ranked ID lists using
// smoothing constant k (defaults to 60 when k <= 0). Within any single ranking
// list, duplicate IDs keep their earliest rank. Output is sorted by Score
// descending with deterministic first-seen order tie-breaking.
func RRF[ID comparable](rankings [][]ID, k float64) []Scored[ID] {
	if len(rankings) == 0 {
		return nil
	}
	if k <= 0 {
		k = 60
	}

	type acc struct {
		score     float64
		firstSeen int
	}
	totals := make(map[ID]acc)
	orderCounter := 0

	for _, list := range rankings {
		if len(list) == 0 {
			continue
		}
		seenInList := make(map[ID]struct{}, len(list))
		for rank, id := range list {
			if _, dup := seenInList[id]; dup {
				continue
			}
			seenInList[id] = struct{}{}
			cur, ok := totals[id]
			if !ok {
				cur.firstSeen = orderCounter
				orderCounter++
			}
			cur.score += 1.0 / (k + float64(rank+1))
			totals[id] = cur
		}
	}

	if len(totals) == 0 {
		return nil
	}

	type item struct {
		id        ID
		score     float64
		firstSeen int
	}
	items := make([]item, 0, len(totals))
	for id, v := range totals {
		items = append(items, item{id: id, score: v.score, firstSeen: v.firstSeen})
	}
	sort.Slice(items, func(i, j int) bool {
		if items[i].score != items[j].score {
			return items[i].score > items[j].score
		}
		return items[i].firstSeen < items[j].firstSeen
	})

	out := make([]Scored[ID], len(items))
	for i, it := range items {
		out[i] = Scored[ID]{ID: it.id, Score: it.score}
	}
	return out
}

// Normalize returns a new slice with scores scaled into [0, 1] without mutating
// the input slice. Batches already within [0, 1] preserve their calibrated values;
// out-of-range batches are min-max rescaled, or clamped when spread is negligible.
func Normalize(scores []float64) []float64 {
	if len(scores) == 0 {
		return nil
	}
	out := make([]float64, len(scores))
	minScore := math.Inf(1)
	maxScore := math.Inf(-1)

	for i, s := range scores {
		if math.IsNaN(s) {
			s = 0
		}
		out[i] = s
		if s < minScore {
			minScore = s
		}
		if s > maxScore {
			maxScore = s
		}
	}

	if minScore >= 0.0 && maxScore <= 1.0 {
		return out
	}

	span := maxScore - minScore
	if math.IsInf(span, 0) || span < 1e-9 {
		for i, s := range out {
			if s < 0.0 {
				out[i] = 0.0
			} else if s > 1.0 {
				out[i] = 1.0
			}
		}
		return out
	}

	invSpan := 1.0 / span
	for i, s := range out {
		out[i] = (s - minScore) * invSpan
	}
	return out
}
