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
//  RAGFlow internal/tokenizer/spm_vocab.go: uses internal/trie.DoubleArray
//  and instance-owned sync.Pool (no global mutable pool state).

package count

import (
	"fmt"
	"math"
	"sync"
	"unicode/utf8"

	"github.com/SummerTea/yuwen/internal/trie"
)

const (
	spmViterbiUnk     = int32(-1)
	spmViterbiByteRun = int32(-2)
	spmNegInf         = -math.MaxFloat64
)

type spmVocab struct {
	trie         *trie.DoubleArray
	scores       []float32
	byteByValue  [256]int32
	unkScore     float32
	unkID        int32
	byteFallback bool

	pool sync.Pool
}

type spmViterbiScratch struct {
	best    []float64
	count   []int32
	prev    []int32
	pieceAt []int32
}

func newSPMVocab(keys []string, ids []int32, scores []float32, unkScore float32,
	unkID int32, byteByValue *[256]int32, byteFallback bool) (*spmVocab, error) {
	if len(keys) == 0 || len(keys) != len(ids) || len(scores) == 0 {
		return nil, ErrEmptyVocab
	}
	for _, id := range ids {
		if id < 0 || int(id) >= len(scores) {
			return nil, fmt.Errorf("%w: piece id %d outside score table (%d)", ErrInvalidFormat, id, len(scores))
		}
	}
	da, err := trie.Build(keys, ids)
	if err != nil {
		return nil, fmt.Errorf("%w: building piece trie: %v", ErrInvalidFormat, err)
	}
	v := &spmVocab{
		trie:         da,
		scores:       scores,
		unkScore:     unkScore,
		unkID:        unkID,
		byteFallback: byteFallback,
		pool: sync.Pool{
			New: func() any { return &spmViterbiScratch{} },
		},
	}
	for i := range v.byteByValue {
		v.byteByValue[i] = -1
	}
	if byteByValue != nil {
		v.byteByValue = *byteByValue
	}
	return v, nil
}

func (v *spmVocab) arrayBytes() uint64 {
	if v == nil {
		return 0
	}
	return v.trie.ArrayBytes()
}

func (v *spmVocab) scoresBytes() uint64 {
	if v == nil {
		return 0
	}
	return uint64(len(v.scores)) * 4
}

func (v *spmVocab) count(text string) int {
	if v == nil || len(text) == 0 {
		return 0
	}
	n, _ := v.viterbi(text, false)
	return n
}

func (v *spmVocab) tokenIDs(text string) []int32 {
	if v == nil || len(text) == 0 {
		return nil
	}
	_, ids := v.viterbi(text, true)
	return ids
}

func (v *spmVocab) viterbi(s string, wantIDs bool) (int, []int32) {
	n := len(s)
	sc := v.pool.Get().(*spmViterbiScratch)
	defer v.pool.Put(sc)

	best := resliceFloat64(&sc.best, n+1)
	cnt := resliceInt32(&sc.count, n+1)
	var prev, pieceAt []int32
	if wantIDs {
		prev = resliceInt32(&sc.prev, n+1)
		pieceAt = resliceInt32(&sc.pieceAt, n+1)
	}
	for i := range best {
		best[i] = spmNegInf
		cnt[i] = 0
	}
	best[0] = 0

	for i := 0; i < n; i++ {
		if best[i] == spmNegInf {
			continue
		}
		matched := false
		v.trie.CommonPrefixSearch(s, i, func(end int, id int32) bool {
			matched = true
			if cand := best[i] + float64(v.scores[id]); cand > best[end] {
				best[end] = cand
				cnt[end] = cnt[i] + 1
				if wantIDs {
					prev[end], pieceAt[end] = int32(i), id
				}
			}
			return true
		})
		if matched {
			continue
		}

		runEnd := i
		for runEnd < n {
			_, size := utf8.DecodeRuneInString(s[runEnd:])
			if size <= 0 || v.trie.HasPrefixAt(s, runEnd) {
				break
			}
			runEnd += size
		}
		if runEnd == i {
			return int(cnt[i]), nil
		}
		if v.byteFallback {
			score := float64(0)
			for k := i; k < runEnd; k++ {
				if idx := v.byteByValue[s[k]]; idx >= 0 {
					score += float64(v.scores[idx])
				} else {
					score += float64(v.unkScore)
				}
			}
			if cand := best[i] + score; cand > best[runEnd] {
				best[runEnd] = cand
				cnt[runEnd] = cnt[i] + int32(runEnd-i)
				if wantIDs {
					prev[runEnd], pieceAt[runEnd] = int32(i), spmViterbiByteRun
				}
			}
			continue
		}
		if cand := best[i] + float64(v.unkScore); cand > best[runEnd] {
			best[runEnd] = cand
			cnt[runEnd] = cnt[i] + 1
			if wantIDs {
				prev[runEnd], pieceAt[runEnd] = int32(i), spmViterbiUnk
			}
		}
	}

	if best[n] == spmNegInf {
		return n, nil
	}
	if !wantIDs {
		return int(cnt[n]), nil
	}

	ids := make([]int32, 0, cnt[n])
	for pos := n; pos > 0; {
		switch pieceAt[pos] {
		case spmViterbiUnk:
			ids = append(ids, v.unkID)
		case spmViterbiByteRun:
			for k := pos - 1; k >= int(prev[pos]); k-- {
				if idx := v.byteByValue[s[k]]; idx >= 0 {
					ids = append(ids, idx)
				} else {
					ids = append(ids, v.unkID)
				}
			}
		default:
			ids = append(ids, pieceAt[pos])
		}
		pos = int(prev[pos])
	}
	for i, j := 0, len(ids)-1; i < j; i, j = i+1, j-1 {
		ids[i], ids[j] = ids[j], ids[i]
	}
	return len(ids), ids
}

func resliceFloat64(buf *[]float64, n int) []float64 {
	if cap(*buf) < n {
		*buf = make([]float64, n)
	} else {
		*buf = (*buf)[:n]
	}
	return *buf
}

func resliceInt32(buf *[]int32, n int) []int32 {
	if cap(*buf) < n {
		*buf = make([]int32, n)
	} else {
		*buf = (*buf)[:n]
	}
	return *buf
}
