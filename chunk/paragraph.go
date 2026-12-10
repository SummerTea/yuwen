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
// RAGFlow internal/parser/chunk/split.go (splitByParagraph): added
// DoubleNewline option and exact UTF-8 byte offsets.

package chunk

import "regexp"

var reDoubleNewlineSep = regexp.MustCompile(`\r?\n(?:[ \t]*\r?\n)+`)

// ParagraphConfig configures ParagraphChunker.
type ParagraphConfig struct {
	DoubleNewline bool    // false splits on every '\n'; true splits on blank lines
	Counter       Counter // defaults to RuneCounter
}

// ParagraphChunker splits text by paragraph boundaries and trims blank entries.
type ParagraphChunker struct {
	doubleNewline bool
	counter       Counter
}

// NewParagraph creates a ParagraphChunker with cfg.
func NewParagraph(cfg ParagraphConfig) *ParagraphChunker {
	return &ParagraphChunker{
		doubleNewline: cfg.DoubleNewline,
		counter:       effectiveCounter(cfg.Counter),
	}
}

// Chunk splits text into trimmed non-empty paragraph chunks with contiguous indices.
func (c *ParagraphChunker) Chunk(text string) []Chunk {
	if text == "" {
		return nil
	}
	var chunks []Chunk
	if !c.doubleNewline {
		start := 0
		for i := 0; i <= len(text); i++ {
			if i == len(text) || text[i] == '\n' {
				if s, e, ok := trimSpan(text, start, i); ok {
					chunks = append(chunks, makeChunk(len(chunks), text[s:e], s, e, nil, c.counter))
				}
				start = i + 1
			}
		}
		return chunks
	}

	locs := reDoubleNewlineSep.FindAllStringIndex(text, -1)
	start := 0
	for _, loc := range locs {
		if s, e, ok := trimSpan(text, start, loc[0]); ok {
			chunks = append(chunks, makeChunk(len(chunks), text[s:e], s, e, nil, c.counter))
		}
		start = loc[1]
	}
	if s, e, ok := trimSpan(text, start, len(text)); ok {
		chunks = append(chunks, makeChunk(len(chunks), text[s:e], s, e, nil, c.counter))
	}
	return chunks
}
