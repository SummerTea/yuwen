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
// RAGFlow internal/parser/chunk/split.go (splitSentences): added decimal
// guard for default '.', KeepDelimiter support, MaxSize greedy packing, and
// UTF-8 byte offsets.

package chunk

import (
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"
)

var defaultSentenceBoundaries = []string{"。", "！", "？", "；", ".", "!", "?", ";", "\n"}

// SentenceConfig configures SentenceChunker.
type SentenceConfig struct {
	Boundaries    []string // defaults to CJK + ASCII sentence endings and '\n'
	KeepDelimiter bool     // retain trailing sentence delimiter on each chunk
	MaxSize       int      // optional greedy sentence packing budget; <= 0 emits 1 sentence/chunk
	Counter       Counter  // defaults to RuneCounter
}

// SentenceChunker splits text on sentence boundaries and optionally packs
// consecutive sentences up to MaxSize.
type SentenceChunker struct {
	boundaries    []string
	isDefault     bool
	keepDelimiter bool
	maxSize       int
	counter       Counter
}

// NewSentence creates a SentenceChunker with cfg.
func NewSentence(cfg SentenceConfig) *SentenceChunker {
	isDefault := len(cfg.Boundaries) == 0
	var bounds []string
	if isDefault {
		bounds = slices.Clone(defaultSentenceBoundaries)
	} else {
		for _, b := range cfg.Boundaries {
			if b != "" {
				bounds = append(bounds, b)
			}
		}
		if len(bounds) == 0 {
			bounds = slices.Clone(defaultSentenceBoundaries)
			isDefault = true
		}
	}
	return &SentenceChunker{
		boundaries:    bounds,
		isDefault:     isDefault,
		keepDelimiter: cfg.KeepDelimiter,
		maxSize:       cfg.MaxSize,
		counter:       effectiveCounter(cfg.Counter),
	}
}

// Chunk splits text into sentence chunks.
func (c *SentenceChunker) Chunk(text string) []Chunk {
	if text == "" {
		return nil
	}
	raw := c.splitRawSentences(text)
	if len(raw) == 0 {
		return nil
	}
	if c.maxSize <= 0 {
		out := make([]Chunk, len(raw))
		for i, s := range raw {
			out[i] = makeChunk(i, text[s.start:s.end], s.start, s.end, nil, c.counter)
		}
		return out
	}

	var packed []Chunk
	grpStart := raw[0].start
	grpEnd := raw[0].end
	for _, s := range raw[1:] {
		cand := strings.TrimSpace(text[grpStart:s.end])
		if c.counter.Count(cand) <= c.maxSize {
			grpEnd = s.end
			continue
		}
		spanText := strings.TrimSpace(text[grpStart:grpEnd])
		if spanText != "" {
			packed = append(packed, makeChunk(len(packed), spanText, grpStart, grpEnd, nil, c.counter))
		}
		grpStart = s.start
		grpEnd = s.end
	}
	if spanText := strings.TrimSpace(text[grpStart:grpEnd]); spanText != "" {
		packed = append(packed, makeChunk(len(packed), spanText, grpStart, grpEnd, nil, c.counter))
	}
	return packed
}

type byteSpan struct {
	start int
	end   int
}

func (c *SentenceChunker) splitRawSentences(text string) []byteSpan {
	var spans []byteSpan
	segStart := 0
	n := len(text)
	for i := 0; i < n; {
		matched := ""
		for _, b := range c.boundaries {
			if i+len(b) <= n && text[i:i+len(b)] == b {
				if c.isDefault && b == "." && isDecimalDot(text, i) {
					continue
				}
				matched = b
				break
			}
		}
		if matched != "" {
			if s, e, ok := trimSpan(text, segStart, i); ok {
				if c.keepDelimiter {
					e = i + len(matched)
				}
				spans = append(spans, byteSpan{start: s, end: e})
			}
			i += len(matched)
			segStart = i
			continue
		}
		_, size := utf8.DecodeRuneInString(text[i:])
		i += size
	}
	if segStart < n {
		if s, e, ok := trimSpan(text, segStart, n); ok {
			spans = append(spans, byteSpan{start: s, end: e})
		}
	}
	return spans
}

func isDecimalDot(text string, dotIdx int) bool {
	if dotIdx <= 0 || dotIdx+1 >= len(text) {
		return false
	}
	prev := text[dotIdx-1]
	next := text[dotIdx+1]
	return prev >= '0' && prev <= '9' && next >= '0' && next <= '9'
}

func trimSpan(text string, start, end int) (int, int, bool) {
	for start < end {
		r, sz := utf8.DecodeRuneInString(text[start:end])
		if !unicode.IsSpace(r) {
			break
		}
		start += sz
	}
	for end > start {
		r, sz := utf8.DecodeLastRuneInString(text[start:end])
		if !unicode.IsSpace(r) {
			break
		}
		end -= sz
	}
	if start >= end {
		return 0, 0, false
	}
	return start, end, true
}
