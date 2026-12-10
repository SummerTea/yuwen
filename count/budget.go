//
//  Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
//
//  Licensed under the Apache License, Version 2.0 (the "License");
//  you may not use this file except in compliance with the License.
//  You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
//  Unless required by applicable law or agreed to in writing, software
//  distributed under the License is distributed on an "AS IS" BASIS,
//  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//  See the License for the specific language governing permissions and
//  limitations under the License.
//
//  Modified/derived for github.com/SummerTea/yuwen (package count) from
//  RAGFlow internal/tokenizer/{trim_limit.go,message_fit.go,embedlimit.go}.

package count

import (
	"math"
	"slices"
)

const (
	// EmbeddingMarginRatio is the safety margin kept below a model's declared
	// input token limit to accommodate minor tokenizer or framing variance.
	EmbeddingMarginRatio = 0.02
	// EmbeddingMarginFloor is the minimum safety margin in tokens.
	EmbeddingMarginFloor = 32
	// DefaultMessageBudget is the default token budget used by FitMessages when
	// budget <= 0.
	DefaultMessageBudget = 8192
)

// Message represents a chat message for FitMessages. Role "system" receives
// special retention and proportional trimming priority.
type Message struct {
	Role    string
	Content string
}

// TrimToLimit returns the longest valid UTF-8 rune prefix of text whose token
// count under c is at most limit. If c is nil, Heuristic{} is used.
func TrimToLimit(c Counter, text string, limit int) string {
	if c == nil {
		var h Heuristic
		c = &h
	}
	return trimToRuneLimitByCount(text, limit, c.Count)
}

// EmbeddingTokenLimit computes the safe input token budget for an embedding
// model whose declared max input window is maxTokens.
func EmbeddingTokenLimit(maxTokens int) int {
	if maxTokens <= 0 {
		return 0
	}
	margin := int(math.Ceil(float64(maxTokens) * EmbeddingMarginRatio))
	if margin < EmbeddingMarginFloor {
		margin = EmbeddingMarginFloor
	}
	if margin >= maxTokens {
		if maxTokens <= 1 {
			return maxTokens
		}
		return maxTokens / 2
	}
	return maxTokens - margin
}

// FitMessages trims msgs so the kept messages fit within budget tokens under c.
// If c is nil, Heuristic{} is used. If budget <= 0, DefaultMessageBudget is used.
//
// FitMessages never mutates msgs and returns:
//   - kept: retained messages (trimmed when needed) in original order
//   - keptIdx: original indices in msgs corresponding to kept
//   - count: total token count across kept under c
func FitMessages(c Counter, msgs []Message, budget int) (kept []Message, keptIdx []int, count int) {
	if c == nil {
		var h Heuristic
		c = &h
	}
	if budget <= 0 {
		budget = DefaultMessageBudget
	}
	if len(msgs) == 0 {
		return nil, nil, 0
	}

	// Step 1: everything fits as-is.
	if total := countMessages(c, msgs); total <= budget {
		kept = slices.Clone(msgs)
		keptIdx = make([]int, len(msgs))
		for i := range keptIdx {
			keptIdx[i] = i
		}
		return kept, keptIdx, total
	}

	// Step 2: keep all system messages plus the last non-system message.
	kept = make([]Message, 0, len(msgs))
	keptIdx = make([]int, 0, len(msgs))
	lastNonSystem := -1
	for i := range msgs {
		if msgs[i].Role == "system" {
			kept = append(kept, msgs[i])
			keptIdx = append(keptIdx, i)
		} else {
			lastNonSystem = i
		}
	}
	if lastNonSystem >= 0 {
		kept = append(kept, msgs[lastNonSystem])
		keptIdx = append(keptIdx, lastNonSystem)
	}
	if len(kept) == 0 {
		return nil, nil, 0
	}
	if total := countMessages(c, kept); total <= budget {
		return kept, keptIdx, total
	}

	// Step 3: trim proportionally.
	if len(kept) == 1 {
		kept[0].Content = TrimToLimit(c, kept[0].Content, budget)
		return kept, keptIdx, countMessages(c, kept)
	}

	if lastNonSystem < 0 {
		counts := make([]int, len(kept))
		for i := range kept {
			counts[i] = c.Count(kept[i].Content)
		}
		trimSystems(c, kept, budget, counts)
		return kept, keptIdx, countMessages(c, kept)
	}

	sys := kept[:len(kept)-1]
	last := &kept[len(kept)-1]
	sysCounts := make([]int, len(sys))
	sysTotal := 0
	for i := range sys {
		sysCounts[i] = c.Count(sys[i].Content)
		sysTotal += sysCounts[i]
	}
	lastCount := c.Count(last.Content)
	total := sysTotal + lastCount
	if total <= 0 {
		return kept, keptIdx, 0
	}

	if float64(sysTotal)/float64(total) > 0.8 {
		preserved := min(lastCount, budget)
		last.Content = TrimToLimit(c, last.Content, preserved)
		trimSystems(c, sys, max(0, budget-preserved), sysCounts)
	} else {
		preserved := min(sysTotal, budget)
		trimSystems(c, sys, preserved, sysCounts)
		last.Content = TrimToLimit(c, last.Content, max(0, budget-preserved))
	}
	return kept, keptIdx, countMessages(c, kept)
}

func trimSystems(c Counter, sys []Message, budget int, counts []int) {
	if len(sys) == 0 {
		return
	}
	if budget <= 0 {
		for i := range sys {
			sys[i].Content = ""
		}
		return
	}
	useCounts := counts != nil && len(counts) == len(sys)
	total := 0
	if useCounts {
		for _, v := range counts {
			total += v
		}
	} else {
		for i := range sys {
			total += c.Count(sys[i].Content)
		}
	}
	if total <= 0 {
		return
	}
	remaining := budget
	for i := range sys {
		limit := remaining
		if i < len(sys)-1 {
			var tokens int
			if useCounts {
				tokens = counts[i]
			} else {
				tokens = c.Count(sys[i].Content)
			}
			limit = int(float64(budget) * float64(tokens) / float64(total))
			if limit > remaining {
				limit = remaining
			}
		}
		sys[i].Content = TrimToLimit(c, sys[i].Content, limit)
		remaining -= c.Count(sys[i].Content)
	}
}

func countMessages(c Counter, msgs []Message) int {
	total := 0
	for i := range msgs {
		total += c.Count(msgs[i].Content)
	}
	return total
}

func trimToRuneLimitByCount(text string, limit int, countTokens func(string) int) string {
	if limit <= 0 || text == "" {
		return ""
	}
	if countTokens(text) <= limit {
		return text
	}
	runes := []rune(text)
	lo, hi := 0, len(runes)
	for lo < hi {
		mid := (lo + hi + 1) / 2
		if countTokens(string(runes[:mid])) <= limit {
			lo = mid
		} else {
			hi = mid - 1
		}
	}
	return string(runes[:lo])
}
