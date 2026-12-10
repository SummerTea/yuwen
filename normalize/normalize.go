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
// Modified/derived for github.com/SummerTea/yuwen (package normalize) from
// RAGFlow internal/common/string_utils.go and internal/service/nlp/query_builder.go.

package normalize

import (
	"regexp"
	"strings"
)

var (
	reEngZhNum = regexp.MustCompile(`([A-Za-z]+[0-9]*)([\x{4e00}-\x{9fa5}]+)`)
	reEngZh    = regexp.MustCompile(`([A-Za-z])([\x{4e00}-\x{9fa5}]+)`)
	reZhEngNum = regexp.MustCompile(`([\x{4e00}-\x{9fa5}]+)([A-Za-z]+[0-9]*)`)
	reZhEng    = regexp.MustCompile(`([\x{4e00}-\x{9fa5}]+)([A-Za-z])`)

	reRedundantSpacePass1 = regexp.MustCompile(`([^\p{L}\p{M}\p{N}_.,)>]) +([^ ])`)
	reRedundantSpacePass2 = regexp.MustCompile(`([^ ]) +([^\p{L}\p{M}\p{N}_.,(<])`)

	reMarkdownFenceOpen  = regexp.MustCompile(`^\s*` + "```" + `markdown\s*\n?`)
	reMarkdownFenceClose = regexp.MustCompile(`\n?\s*` + "```" + `\s*$`)

	reHorizSpace = regexp.MustCompile(`[ \t]+`)
	reMultiNL    = regexp.MustCompile(`\n{3,}`)
)

// FullToHalf converts full-width ASCII characters (U+FF01..U+FF5E) and
// ideographic spaces (U+3000) to their half-width ASCII equivalents.
func FullToHalf(s string) string {
	hasWide := false
	for i := 0; i < len(s); i++ {
		if s[i] >= 0x80 {
			hasWide = true
			break
		}
	}
	if !hasWide {
		return s
	}

	var b strings.Builder
	b.Grow(len(s))
	changed := false
	for _, r := range s {
		switch {
		case r == 0x3000:
			b.WriteByte(' ')
			changed = true
		case r >= 0xFF01 && r <= 0xFF5E:
			b.WriteRune(r - 0xFEE0)
			changed = true
		default:
			b.WriteRune(r)
		}
	}
	if !changed {
		return s
	}
	return b.String()
}

// AddSpaceBetweenEngZh inserts spaces at boundaries between ASCII
// letters/digits and CJK unified ideographs to aid tokenization.
func AddSpaceBetweenEngZh(s string) string {
	if s == "" {
		return s
	}
	s = reEngZhNum.ReplaceAllString(s, "$1 $2")
	s = reEngZh.ReplaceAllString(s, "$1 $2")
	s = reZhEngNum.ReplaceAllString(s, "$1 $2")
	s = reZhEng.ReplaceAllString(s, "$1 $2")
	return s
}

// RemoveRedundantSpaces removes redundant spaces around punctuation marks
// while preserving word boundaries across Unicode scripts.
func RemoveRedundantSpaces(s string) string {
	if s == "" {
		return s
	}
	s = reRedundantSpacePass1.ReplaceAllString(s, "$1$2")
	s = reRedundantSpacePass2.ReplaceAllString(s, "$1$2")
	return s
}

// CleanMarkdownBlock strips an outer ```markdown ... ``` fence when an opening
// markdown code fence is present and trims surrounding whitespace.
func CleanMarkdownBlock(s string) string {
	if reMarkdownFenceOpen.MatchString(s) {
		s = reMarkdownFenceOpen.ReplaceAllString(s, "")
		s = reMarkdownFenceClose.ReplaceAllString(s, "")
	}
	return strings.TrimSpace(s)
}

// CleanNewlines normalizes CRLF/CR line endings to LF and collapses three or
// more consecutive newlines into two.
func CleanNewlines(s string) string {
	if s == "" {
		return s
	}
	s = strings.ReplaceAll(s, "\r\n", "\n")
	s = strings.ReplaceAll(s, "\r", "\n")
	return reMultiNL.ReplaceAllString(s, "\n\n")
}

// NormalizeWhitespace normalizes line endings, collapses runs of horizontal
// spaces/tabs on each line to a single space, trims per-line edge spaces, and
// trims outer whitespace.
func NormalizeWhitespace(s string) string {
	if s == "" {
		return ""
	}
	s = CleanNewlines(s)
	lines := strings.Split(s, "\n")
	for i, line := range lines {
		line = reHorizSpace.ReplaceAllString(line, " ")
		lines[i] = strings.TrimSpace(line)
	}
	return strings.TrimSpace(CleanNewlines(strings.Join(lines, "\n")))
}
