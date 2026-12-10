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
// RAGFlow internal/parser/chunk/postprocess.go.

package chunk

import (
	"slices"
	"strings"

	"github.com/SummerTea/yuwen/normalize"
)

const defaultMergeTargetSize = 500

// MergeConfig configures Merge.
type MergeConfig struct {
	TargetSize int     // target max merged size via Counter (defaults to 500 if <= 0)
	Separator  string  // join separator between merged chunks (defaults to " ")
	Counter    Counter // defaults to RuneCounter
}

// Merge greedily merges consecutive small chunks up to TargetSize measured by
// Counter and re-indexes the resulting chunks 0..n-1.
func Merge(chunks []Chunk, cfg MergeConfig) []Chunk {
	if len(chunks) == 0 {
		return nil
	}
	target := cfg.TargetSize
	if target <= 0 {
		target = defaultMergeTargetSize
	}
	sep := cfg.Separator
	if sep == "" {
		sep = " "
	}
	counter := effectiveCounter(cfg.Counter)
	sepSize := counter.Count(sep)

	var merged []Chunk
	var buf strings.Builder
	bufSize := 0
	var bufHeaders []string
	bufHeadersValid := false
	bufCount := 0
	lastStart, lastEnd := -1, -1

	flush := func() {
		if bufCount == 0 {
			return
		}
		text := buf.String()
		start, end := -1, -1
		if bufCount == 1 {
			start, end = lastStart, lastEnd
		}
		var hdrs []string
		if bufHeadersValid {
			hdrs = cloneHeaders(bufHeaders)
		}
		merged = append(merged, makeChunk(len(merged), text, start, end, hdrs, counter))
		buf.Reset()
		bufSize = 0
		bufHeaders = nil
		bufHeadersValid = false
		bufCount = 0
		lastStart, lastEnd = -1, -1
	}

	for _, c := range chunks {
		cSize := counter.Count(c.Text)
		if cSize >= target {
			flush()
			ch := makeChunk(len(merged), c.Text, c.Start, c.End, c.Headers, counter)
			merged = append(merged, ch)
			continue
		}
		if bufCount == 0 {
			buf.WriteString(c.Text)
			bufSize = cSize
			bufHeaders = c.Headers
			bufHeadersValid = len(c.Headers) > 0
			bufCount = 1
			lastStart, lastEnd = c.Start, c.End
			continue
		}
		if bufSize+sepSize+cSize > target {
			flush()
			buf.WriteString(c.Text)
			bufSize = cSize
			bufHeaders = c.Headers
			bufHeadersValid = len(c.Headers) > 0
			bufCount = 1
			lastStart, lastEnd = c.Start, c.End
			continue
		}
		buf.WriteString(sep)
		buf.WriteString(c.Text)
		bufSize += sepSize + cSize
		bufCount++
		if bufHeadersValid && !slices.Equal(bufHeaders, c.Headers) {
			bufHeadersValid = false
			bufHeaders = nil
		}
	}
	flush()
	return merged
}

// FilterConfig configures Filter.
type FilterConfig struct {
	MinSize        int     // drop chunks whose Counter.Count(Text) < MinSize (when > 0)
	DropEmpty      bool    // drop chunks that are empty or whitespace-only
	DropDuplicates bool    // preserve first occurrence of exact Chunk.Text and drop repeats
	Counter        Counter // defaults to RuneCounter
}

// Filter removes empty, undersized, or duplicate chunks and re-indexes 0..n-1.
func Filter(chunks []Chunk, cfg FilterConfig) []Chunk {
	if len(chunks) == 0 {
		return nil
	}
	counter := effectiveCounter(cfg.Counter)
	var seen map[string]struct{}
	if cfg.DropDuplicates {
		seen = make(map[string]struct{}, len(chunks))
	}
	out := make([]Chunk, 0, len(chunks))
	for _, c := range chunks {
		if cfg.DropEmpty && strings.TrimSpace(c.Text) == "" {
			continue
		}
		sz := counter.Count(c.Text)
		if cfg.MinSize > 0 && sz < cfg.MinSize {
			continue
		}
		if cfg.DropDuplicates {
			if _, dup := seen[c.Text]; dup {
				continue
			}
			seen[c.Text] = struct{}{}
		}
		out = append(out, Chunk{
			Index:    len(out),
			Text:     c.Text,
			Size:     sz,
			Start:    c.Start,
			End:      c.End,
			Headers:  cloneHeaders(c.Headers),
			Language: normalize.DetectLanguage(c.Text),
		})
	}
	return out
}
