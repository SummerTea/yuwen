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

package chunk

import (
	"slices"
	"strings"
)

const defaultRecursiveSize = 512

var defaultRecursiveSeparators = []string{
	"\n\n", "\r\n", "\n", "\r",
	"。", "！", "？", ".", "!", "?", "；", ";",
	" ", "",
}

// RecursiveConfig configures RecursiveChunker.
type RecursiveConfig struct {
	Size          int      // target max size per chunk (defaults to 512 if <= 0)
	Overlap       int      // overlap budget between merged splits, clamped to [0, Size-1]
	Separators    []string // hierarchy of separators; defaults to paragraphs -> lines -> sentences -> spaces -> runes
	KeepSeparator bool     // attach separator to preceding split segment
	Counter       Counter  // defaults to RuneCounter
}

// RecursiveChunker recursively splits text along a hierarchy of separators and
// falls back to LengthChunker when no separator can reduce a segment below Size.
type RecursiveChunker struct {
	size          int
	overlap       int
	separators    []string
	keepSeparator bool
	counter       Counter
	fallbackLen   *LengthChunker
}

// NewRecursive creates a RecursiveChunker with cfg.
func NewRecursive(cfg RecursiveConfig) *RecursiveChunker {
	size := cfg.Size
	if size <= 0 {
		size = defaultRecursiveSize
	}
	overlap := max(cfg.Overlap, 0)
	if overlap >= size {
		overlap = size - 1
	}
	seps := cfg.Separators
	if len(seps) == 0 {
		seps = slices.Clone(defaultRecursiveSeparators)
	} else {
		seps = slices.Clone(seps)
	}
	counter := effectiveCounter(cfg.Counter)
	return &RecursiveChunker{
		size:          size,
		overlap:       overlap,
		separators:    seps,
		keepSeparator: cfg.KeepSeparator,
		counter:       counter,
		fallbackLen:   NewLength(LengthConfig{Size: size, Overlap: overlap, Counter: counter}),
	}
}

// Chunk splits text recursively and returns non-empty chunks indexed 0..n-1.
func (c *RecursiveChunker) Chunk(text string) []Chunk {
	if strings.TrimSpace(text) == "" {
		return nil
	}
	parts := c.splitText(text, c.separators)
	out := make([]Chunk, 0, len(parts))
	for _, p := range parts {
		if strings.TrimSpace(p) == "" {
			continue
		}
		out = append(out, makeChunk(len(out), p, -1, -1, nil, c.counter))
	}
	return out
}

func (c *RecursiveChunker) splitText(text string, separators []string) []string {
	if text == "" {
		return nil
	}
	if c.counter.Count(text) <= c.size {
		return []string{text}
	}

	if len(separators) == 0 {
		return c.splitByLengthTexts(text)
	}

	sep := separators[len(separators)-1]
	var newSeps []string
	for i, s := range separators {
		if s == "" {
			sep = ""
			newSeps = nil
			break
		}
		if strings.Contains(text, s) {
			sep = s
			newSeps = separators[i+1:]
			break
		}
	}

	if sep == "" {
		return c.splitByLengthTexts(text)
	}

	splits := splitKeepSep(text, sep, c.keepSeparator)
	var finalChunks []string
	var good []string
	var goodLens []int

	flushGood := func() {
		if len(good) == 0 {
			return
		}
		finalChunks = append(finalChunks, c.mergeSplits(good, goodLens)...)
		good = nil
		goodLens = nil
	}

	for _, s := range splits {
		sLen := c.counter.Count(s)
		if sLen <= c.size {
			good = append(good, s)
			goodLens = append(goodLens, sLen)
			continue
		}
		flushGood()
		if len(newSeps) == 0 {
			finalChunks = append(finalChunks, c.splitByLengthTexts(s)...)
		} else {
			finalChunks = append(finalChunks, c.splitText(s, newSeps)...)
		}
	}
	flushGood()
	return finalChunks
}

func (c *RecursiveChunker) splitByLengthTexts(text string) []string {
	chunks := c.fallbackLen.Chunk(text)
	out := make([]string, len(chunks))
	for i, ch := range chunks {
		out[i] = ch.Text
	}
	return out
}

func (c *RecursiveChunker) mergeSplits(splits []string, lengths []int) []string {
	docs := make([]string, 0, len(splits))
	var current []string
	total := 0

	for i, d := range splits {
		dLen := lengths[i]
		if len(current) > 0 && c.counter.Count(strings.Join(current, "")+d) > c.size {
			if joined := strings.Join(current, ""); joined != "" {
				docs = append(docs, joined)
			}
			if c.overlap > 0 {
				for len(current) > 0 && (total > c.overlap || c.counter.Count(strings.Join(current, "")+d) > c.size) {
					total -= c.counter.Count(current[0])
					current = current[1:]
				}
			} else {
				current = nil
				total = 0
			}
		}
		current = append(current, d)
		total += dLen
	}
	if joined := strings.Join(current, ""); joined != "" {
		docs = append(docs, joined)
	}
	return docs
}

func splitKeepSep(text, sep string, keepSep bool) []string {
	if sep == "" {
		return []string{text}
	}
	parts := strings.Split(text, sep)
	out := make([]string, 0, len(parts))
	for i, p := range parts {
		if keepSep && i < len(parts)-1 {
			p += sep
		}
		if p != "" {
			out = append(out, p)
		}
	}
	return out
}
