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
	"strings"
	"unicode/utf8"
)

const (
	defaultMarkdownSize     = 512
	defaultMarkdownMaxLevel = 6
)

type fenceState struct {
	inCode bool
	ch     byte
	length int
}

// step updates fenceState for one line and reports whether the line lies inside
// (or opens/closes) a fenced code block (``` or ~~~).
func (f *fenceState) step(line string) bool {
	trimmed := trimLeadingUpToThreeSpaces(line)
	if !f.inCode {
		if ch, n, rest := parseFenceMarker(trimmed); n >= 3 {
			// Single-line backtick info strings cannot contain unescaped backticks in CommonMark;
			// also treat inline closed ```foo``` on one line as non-opening.
			if ch == '`' && strings.ContainsRune(rest, '`') {
				return false
			}
			f.inCode = true
			f.ch = ch
			f.length = n
			return true
		}
		return false
	}
	if ch, n, rest := parseFenceMarker(trimmed); n >= f.length && ch == f.ch && strings.TrimSpace(rest) == "" {
		f.inCode = false
		f.ch = 0
		f.length = 0
		return true
	}
	return true
}

func trimLeadingUpToThreeSpaces(s string) string {
	i := 0
	for i < len(s) && i < 3 && s[i] == ' ' {
		i++
	}
	return s[i:]
}

func parseFenceMarker(s string) (byte, int, string) {
	if len(s) < 3 || (s[0] != '`' && s[0] != '~') {
		return 0, 0, ""
	}
	ch := s[0]
	n := 0
	for n < len(s) && s[n] == ch {
		n++
	}
	if n < 3 {
		return 0, 0, ""
	}
	return ch, n, s[n:]
}

func parseATXHeading(line string) (level int, full string, ok bool) {
	trimmed := strings.TrimSpace(stripNonPrintable(line))
	if trimmed == "" || trimmed[0] != '#' {
		return 0, "", false
	}
	lvl := 0
	for lvl < len(trimmed) && trimmed[lvl] == '#' {
		lvl++
	}
	if lvl < 1 || lvl > 6 || lvl >= len(trimmed) {
		return 0, "", false
	}
	if trimmed[lvl] != ' ' && trimmed[lvl] != '\t' {
		return 0, "", false
	}
	if strings.TrimSpace(trimmed[lvl+1:]) == "" {
		return 0, "", false
	}
	return lvl, trimmed, true
}

func parseSetextUnderline(line string) (level int, count int, ok bool) {
	trimmed := strings.TrimSpace(line)
	if trimmed == "" {
		return 0, 0, false
	}
	ch := trimmed[0]
	if ch != '=' && ch != '-' {
		return 0, 0, false
	}
	for i := 0; i < len(trimmed); i++ {
		if trimmed[i] != ch {
			return 0, 0, false
		}
	}
	if ch == '=' {
		return 1, len(trimmed), true
	}
	return 2, len(trimmed), true
}

func isValidSetextTitle(prevLine string, prevWasHeadingOrFence bool, underlineLen int) bool {
	if prevWasHeadingOrFence {
		return false
	}
	trimmed := strings.TrimSpace(stripNonPrintable(prevLine))
	if trimmed == "" || strings.HasPrefix(trimmed, "#") || trimmed == "---" || trimmed == "===" {
		return false
	}
	return underlineLen >= utf8.RuneCountInString(trimmed)
}

func stripNonPrintable(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	for _, r := range s {
		if r >= 0x20 && r != 0x7F {
			b.WriteRune(r)
		}
	}
	return b.String()
}

// CountMarkdownHeadings counts ATX (#..######) and valid Setext (=== / ---)
// headings in text while ignoring headings inside fenced code blocks.
func CountMarkdownHeadings(text string) int {
	if text == "" {
		return 0
	}
	lines := strings.Split(strings.ReplaceAll(text, "\r\n", "\n"), "\n")
	var fs fenceState
	count := 0
	prevNonHeading := ""
	prevBlocked := true

	for _, line := range lines {
		if fs.step(line) {
			prevBlocked = true
			prevNonHeading = ""
			continue
		}
		if _, _, ok := parseATXHeading(line); ok {
			count++
			prevBlocked = true
			prevNonHeading = ""
			continue
		}
		if _, ulLen, ok := parseSetextUnderline(line); ok && isValidSetextTitle(prevNonHeading, prevBlocked, ulLen) {
			count++
			prevBlocked = true
			prevNonHeading = ""
			continue
		}
		prevNonHeading = line
		prevBlocked = strings.TrimSpace(line) == ""
	}
	return count
}

// ConvertSetextHeadings converts valid Setext headings (underlined with === or ---)
// outside fenced code blocks into ATX # / ## headings.
func ConvertSetextHeadings(text string) string {
	if text == "" {
		return ""
	}
	normalized := strings.ReplaceAll(text, "\r\n", "\n")
	lines := strings.Split(normalized, "\n")
	out := make([]string, 0, len(lines))
	var fs fenceState

	for i := 0; i < len(lines); i++ {
		line := lines[i]
		if fs.step(line) {
			out = append(out, line)
			continue
		}
		if i+1 < len(lines) {
			// Peek whether next line is also not opening/inside a fence (current fs is not inCode).
			nextTrimmed := trimLeadingUpToThreeSpaces(lines[i+1])
			_, fn, _ := parseFenceMarker(nextTrimmed)
			if fn < 3 {
				if lvl, ulLen, ok := parseSetextUnderline(lines[i+1]); ok && isValidSetextTitle(line, false, ulLen) {
					if _, _, isATX := parseATXHeading(line); !isATX {
						prefix := "#"
						if lvl == 2 {
							prefix = "##"
						}
						out = append(out, prefix+" "+strings.TrimSpace(stripNonPrintable(line)))
						i++ // consume underline
						continue
					}
				}
			}
		}
		out = append(out, line)
	}
	return strings.Join(out, "\n")
}

// MarkdownConfig configures MarkdownChunker.
type MarkdownConfig struct {
	Size        int     // target max size per chunk (defaults to 512 if <= 0)
	MaxLevel    int     // deepest ATX heading level to split on (1..6, defaults to 6)
	OmitHeaders bool    // omit ancestor header breadcrumb lines from Chunk.Text (still recorded in Chunk.Headers)
	Counter     Counter // defaults to RuneCounter
}

// MarkdownChunker splits Markdown documents hierarchically by ATX/Setext
// headings while preserving ancestor heading breadcrumbs and avoiding splits
// inside fenced code blocks.
type MarkdownChunker struct {
	size        int
	maxLevel    int
	omitHeaders bool
	counter     Counter
}

// NewMarkdown creates a MarkdownChunker with cfg.
func NewMarkdown(cfg MarkdownConfig) *MarkdownChunker {
	size := cfg.Size
	if size <= 0 {
		size = defaultMarkdownSize
	}
	maxLvl := cfg.MaxLevel
	if maxLvl <= 0 || maxLvl > defaultMarkdownMaxLevel {
		maxLvl = defaultMarkdownMaxLevel
	}
	return &MarkdownChunker{
		size:        size,
		maxLevel:    maxLvl,
		omitHeaders: cfg.OmitHeaders,
		counter:     effectiveCounter(cfg.Counter),
	}
}

type mdSection struct {
	heading string
	body    string
}

func (s mdSection) headingAndBody() string {
	if s.heading == "" {
		return s.body
	}
	if strings.TrimSpace(s.body) == "" {
		return s.heading
	}
	return s.heading + "\n" + s.body
}

type mdRawEmit struct {
	headers []string
	body    string
}

// Chunk splits markdown text hierarchically by headings.
func (c *MarkdownChunker) Chunk(text string) []Chunk {
	if strings.TrimSpace(text) == "" {
		return nil
	}
	converted := ConvertSetextHeadings(text)
	if CountMarkdownHeadings(converted) == 0 {
		return []Chunk{makeChunk(0, converted, 0, len(converted), nil, c.counter)}
	}

	var raw []mdRawEmit
	c.chunkLevel(converted, 1, nil, &raw)

	out := make([]Chunk, 0, len(raw))
	for _, item := range raw {
		txt := item.body
		if !c.omitHeaders && len(item.headers) > 0 {
			hdrBlock := strings.Join(item.headers, "\n")
			if strings.TrimSpace(txt) == "" {
				txt = hdrBlock
			} else {
				txt = hdrBlock + "\n\n" + txt
			}
		}
		if strings.TrimSpace(txt) == "" && len(item.headers) == 0 {
			continue
		}
		out = append(out, makeChunk(len(out), txt, -1, -1, item.headers, c.counter))
	}
	return out
}

func (c *MarkdownChunker) chunkLevel(text string, level int, parentHeaders []string, out *[]mdRawEmit) {
	if strings.TrimSpace(text) == "" {
		return
	}
	if level > c.maxLevel {
		*out = append(*out, mdRawEmit{headers: cloneHeaders(parentHeaders), body: text})
		return
	}

	sections, hasHeading := splitMarkdownAtLevel(text, level)
	if !hasHeading {
		if level < c.maxLevel {
			c.chunkLevel(text, level+1, parentHeaders, out)
		} else {
			*out = append(*out, mdRawEmit{headers: cloneHeaders(parentHeaders), body: text})
		}
		return
	}

	headerPrefix := ""
	if len(parentHeaders) > 0 {
		headerPrefix = strings.Join(parentHeaders, "\n") + "\n\n"
	}

	var cur []string
	flushCur := func() {
		if len(cur) == 0 {
			return
		}
		*out = append(*out, mdRawEmit{
			headers: cloneHeaders(parentHeaders),
			body:    strings.Join(cur, "\n\n"),
		})
		cur = nil
	}

	for _, sec := range sections {
		secText := sec.headingAndBody()
		if strings.TrimSpace(secText) == "" {
			continue
		}
		if c.counter.Count(headerPrefix+secText) > c.size {
			flushCur()
			nextHeaders := cloneHeaders(parentHeaders)
			if sec.heading != "" {
				nextHeaders = append(nextHeaders, sec.heading)
			}
			if level < c.maxLevel && strings.TrimSpace(sec.body) != "" {
				c.chunkLevel(sec.body, level+1, nextHeaders, out)
			} else if strings.TrimSpace(sec.body) != "" {
				*out = append(*out, mdRawEmit{headers: nextHeaders, body: sec.body})
			} else {
				*out = append(*out, mdRawEmit{headers: cloneHeaders(parentHeaders), body: sec.heading})
			}
			continue
		}

		candidate := secText
		if len(cur) > 0 {
			candidate = strings.Join(cur, "\n\n") + "\n\n" + secText
		}
		if c.counter.Count(headerPrefix+candidate) <= c.size {
			cur = append(cur, secText)
		} else {
			flushCur()
			cur = []string{secText}
		}
	}
	flushCur()
}

func splitMarkdownAtLevel(text string, level int) ([]mdSection, bool) {
	lines := strings.Split(text, "\n")
	var sections []mdSection
	var curLines []string
	curHeading := ""
	found := false
	var fs fenceState

	for _, line := range lines {
		if !fs.step(line) {
			if lvl, full, ok := parseATXHeading(line); ok && lvl == level {
				found = true
				if curHeading != "" || len(curLines) > 0 {
					sections = append(sections, mdSection{
						heading: curHeading,
						body:    strings.Join(curLines, "\n"),
					})
				}
				curHeading = full
				curLines = nil
				continue
			}
		}
		curLines = append(curLines, line)
	}
	if curHeading != "" || len(curLines) > 0 {
		sections = append(sections, mdSection{
			heading: curHeading,
			body:    strings.Join(curLines, "\n"),
		})
	}
	return sections, found
}
