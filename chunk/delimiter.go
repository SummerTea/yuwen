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
// RAGFlow internal/parser/chunk/delim.go: added DelimiterChunker alongside
// delimiter-field parsing and longest-first regexp compilation helpers.

package chunk

import (
	"regexp"
	"sort"
	"strings"
	"unicode/utf8"
)

var reBacktickWrapped = regexp.MustCompile("`([^`]+)`")

// HasWrappedDelimiter reports whether s contains at least one backtick-wrapped token.
func HasWrappedDelimiter(s string) bool {
	if s == "" {
		return false
	}
	return reBacktickWrapped.MatchString(s)
}

// ParseDelimiters converts a legacy delimiter configuration string into a slice
// of delimiter entries: characters outside backticks become single-rune strings,
// while backtick-wrapped spans stay intact as "`...`".
func ParseDelimiters(value string) []string {
	if value == "" {
		return []string{}
	}
	var delimiters []string
	var wrapped strings.Builder
	inWrapped := false
	for _, r := range value {
		if r == '`' {
			if inWrapped {
				wrapped.WriteRune(r)
				delimiters = append(delimiters, wrapped.String())
				wrapped.Reset()
				inWrapped = false
			} else {
				inWrapped = true
				wrapped.WriteRune(r)
			}
			continue
		}
		if inWrapped {
			wrapped.WriteRune(r)
			continue
		}
		delimiters = append(delimiters, string(r))
	}
	if wrapped.Len() > 0 {
		delimiters = append(delimiters, wrapped.String())
	}
	return delimiters
}

// CompileDelimiterPattern compiles delims into a deduplicated, longest-first
// (by rune count) alternation regexp.
//
// Backtick-wrapped entries ("`abc`") contribute their inner literal text.
// Bare entries participate only when keepBare is true. Returns nil if no active
// delimiter remains.
func CompileDelimiterPattern(delims []string, keepBare bool) *regexp.Regexp {
	var out []string
	seen := make(map[string]struct{})
	for _, d := range delims {
		if d == "" {
			continue
		}
		if strings.HasPrefix(d, "`") && strings.HasSuffix(d, "`") && len(d) >= 2 {
			inner := d[1 : len(d)-1]
			if inner == "" {
				continue
			}
			if _, ok := seen[inner]; ok {
				continue
			}
			seen[inner] = struct{}{}
			out = append(out, inner)
			continue
		}
		if !keepBare {
			continue
		}
		if _, ok := seen[d]; ok {
			continue
		}
		seen[d] = struct{}{}
		out = append(out, d)
	}
	if len(out) == 0 {
		return nil
	}
	sort.SliceStable(out, func(i, j int) bool {
		return utf8.RuneCountInString(out[i]) > utf8.RuneCountInString(out[j])
	})
	escaped := make([]string, 0, len(out))
	for _, d := range out {
		escaped = append(escaped, regexp.QuoteMeta(d))
	}
	return regexp.MustCompile(strings.Join(escaped, "|"))
}

// HasCustomDelimiterList reports whether any entry in delims uses backtick wrapping.
func HasCustomDelimiterList(delims []string) bool {
	for _, d := range delims {
		if strings.HasPrefix(d, "`") && strings.HasSuffix(d, "`") && len(d) >= 2 {
			return true
		}
	}
	return false
}

// CustomDelimiterPrefixes returns the inner text of backtick-wrapped entries in
// delims, deduplicated and ordered longest-first by rune count.
func CustomDelimiterPrefixes(delims []string) []string {
	var out []string
	seen := make(map[string]struct{})
	for _, d := range delims {
		if !strings.HasPrefix(d, "`") || !strings.HasSuffix(d, "`") || len(d) < 2 {
			continue
		}
		inner := d[1 : len(d)-1]
		if inner == "" {
			continue
		}
		if _, ok := seen[inner]; ok {
			continue
		}
		seen[inner] = struct{}{}
		out = append(out, inner)
	}
	if len(out) == 0 {
		return nil
	}
	sort.SliceStable(out, func(i, j int) bool {
		return utf8.RuneCountInString(out[i]) > utf8.RuneCountInString(out[j])
	})
	return out
}

// DelimiterConfig configures DelimiterChunker.
type DelimiterConfig struct {
	Delimiters    []string // list of delimiters (supports bare and `wrapped` syntax)
	Raw           string   // alternative legacy delimiter string parsed via ParseDelimiters
	KeepBare      bool     // include bare entries when backtick-wrapped entries are also present
	KeepDelimiter bool     // keep matched delimiter attached to preceding chunk
	Counter       Counter  // defaults to RuneCounter
}

// DelimiterChunker splits text by compiled custom delimiter patterns.
type DelimiterChunker struct {
	pattern       *regexp.Regexp
	keepDelimiter bool
	counter       Counter
}

// NewDelimiter creates a DelimiterChunker from cfg.
func NewDelimiter(cfg DelimiterConfig) *DelimiterChunker {
	var pat *regexp.Regexp
	if cfg.Raw != "" {
		parsed := ParseDelimiters(cfg.Raw)
		keepBare := cfg.KeepBare || !HasWrappedDelimiter(cfg.Raw)
		pat = CompileDelimiterPattern(parsed, keepBare)
	} else if len(cfg.Delimiters) > 0 {
		keepBare := cfg.KeepBare || !HasCustomDelimiterList(cfg.Delimiters)
		pat = CompileDelimiterPattern(cfg.Delimiters, keepBare)
	}
	return &DelimiterChunker{
		pattern:       pat,
		keepDelimiter: cfg.KeepDelimiter,
		counter:       effectiveCounter(cfg.Counter),
	}
}

// Chunk splits text at delimiter matches, trimming whitespace and dropping empty chunks.
func (c *DelimiterChunker) Chunk(text string) []Chunk {
	if text == "" {
		return nil
	}
	if c.pattern == nil {
		s, e, ok := trimSpan(text, 0, len(text))
		if !ok {
			return nil
		}
		return []Chunk{makeChunk(0, text[s:e], s, e, nil, c.counter)}
	}

	locs := c.pattern.FindAllStringIndex(text, -1)
	if len(locs) == 0 {
		s, e, ok := trimSpan(text, 0, len(text))
		if !ok {
			return nil
		}
		return []Chunk{makeChunk(0, text[s:e], s, e, nil, c.counter)}
	}

	var chunks []Chunk
	start := 0
	for _, loc := range locs {
		end := loc[0]
		if c.keepDelimiter {
			end = loc[1]
		}
		if s, e, ok := trimSpan(text, start, end); ok {
			chunks = append(chunks, makeChunk(len(chunks), text[s:e], s, e, nil, c.counter))
		}
		start = loc[1]
	}
	if s, e, ok := trimSpan(text, start, len(text)); ok {
		chunks = append(chunks, makeChunk(len(chunks), text[s:e], s, e, nil, c.counter))
	}
	return chunks
}
