//
// Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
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
// Modified/derived for github.com/SummerTea/yuwen (package chunk) from
// RAGFlow internal/parser/chunk/split.go (splitByLength): added arbitrary Counter
// support with rune-safe binary search and exact UTF-8 byte offsets.

package chunk

import "unicode/utf8"

const defaultLengthSize = 256

// LengthConfig configures LengthChunker.
type LengthConfig struct {
	Size    int     // target max size per chunk (defaults to 256 if <= 0)
	Overlap int     // overlap between consecutive chunks, clamped to [0, Size-1]
	Counter Counter // defaults to RuneCounter
}

// LengthChunker splits text into fixed-size sliding windows with optional overlap.
// It is immutable after construction and safe for concurrent use.
type LengthChunker struct {
	size         int
	overlap      int
	counter      Counter
	isRuneWindow bool
}

// NewLength creates a LengthChunker with cfg.
func NewLength(cfg LengthConfig) *LengthChunker {
	size := cfg.Size
	if size <= 0 {
		size = defaultLengthSize
	}
	overlap := max(cfg.Overlap, 0)
	if overlap >= size {
		overlap = size - 1
	}
	_, isRune := cfg.Counter.(RuneCounter)
	isRuneWindow := cfg.Counter == nil || isRune
	return &LengthChunker{
		size:         size,
		overlap:      overlap,
		counter:      effectiveCounter(cfg.Counter),
		isRuneWindow: isRuneWindow,
	}
}

// Chunk splits text into sliding windows respecting rune boundaries and UTF-8 offsets.
func (c *LengthChunker) Chunk(text string) []Chunk {
	if text == "" {
		return nil
	}
	nRunes := utf8.RuneCountInString(text)
	if nRunes == 0 {
		return nil
	}
	byteOffs := make([]int, 0, nRunes+1)
	for i := range text {
		byteOffs = append(byteOffs, i)
	}
	byteOffs = append(byteOffs, len(text))

	if c.isRuneWindow {
		step := c.size - c.overlap
		chunks := make([]Chunk, 0, (nRunes+step-1)/step)
		for start := 0; start < nRunes; start += step {
			end := min(start+c.size, nRunes)
			bStart, bEnd := byteOffs[start], byteOffs[end]
			chunks = append(chunks, makeChunk(len(chunks), text[bStart:bEnd], bStart, bEnd, nil, c.counter))
			if end == nRunes {
				break
			}
		}
		return chunks
	}

	// Token/custom-counter sliding window via rune-offset binary search.
	var chunks []Chunk
	for start := 0; start < nRunes; {
		bStart := byteOffs[start]
		lo, hi := start+1, nRunes
		best := start + 1
		for lo <= hi {
			mid := (lo + hi) / 2
			if c.counter.Count(text[bStart:byteOffs[mid]]) <= c.size {
				best = mid
				lo = mid + 1
			} else {
				hi = mid - 1
			}
		}
		end := best
		bEnd := byteOffs[end]
		chunks = append(chunks, makeChunk(len(chunks), text[bStart:bEnd], bStart, bEnd, nil, c.counter))
		if end == nRunes {
			break
		}
		if c.overlap <= 0 {
			start = end
			continue
		}
		// Find earliest rune index nextStart in (start, end] whose suffix fits overlap.
		nLo, nHi := start+1, end
		nextStart := end
		for nLo <= nHi {
			mid := (nLo + nHi) / 2
			if c.counter.Count(text[byteOffs[mid]:bEnd]) <= c.overlap {
				nextStart = mid
				nHi = mid - 1
			} else {
				nLo = mid + 1
			}
		}
		if nextStart <= start {
			nextStart = start + 1
		}
		start = nextStart
	}
	return chunks
}
