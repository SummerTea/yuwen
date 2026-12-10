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
// RAGFlow internal/parser/chunk/preprocess.go.

package chunk

import (
	"regexp"
	"strings"
)

var (
	reBlankLines  = regexp.MustCompile(`\n{2,}`)
	reSentenceEnd = regexp.MustCompile(`[.!?。！？]\s*$`)
)

// PreprocessConfig configures stateless line and whitespace cleanup in Preprocess.
type PreprocessConfig struct {
	NormalizeNewlines   bool // normalize CRLF/CR to LF and collapse 2+ newlines to 1
	StripWhitespace     bool // TrimSpace each line
	RemoveEmptyLines    bool // drop empty or whitespace-only lines
	MergeSoftLineBreaks bool // join lines not ending in sentence-ending punctuation with " "
}

// Preprocess cleans text according to cfg prior to chunking.
func Preprocess(text string, cfg PreprocessConfig) string {
	if text == "" {
		return ""
	}
	if cfg.NormalizeNewlines {
		text = strings.ReplaceAll(text, "\r\n", "\n")
		text = strings.ReplaceAll(text, "\r", "\n")
		text = reBlankLines.ReplaceAllString(text, "\n")
	}
	if cfg.StripWhitespace {
		lines := strings.Split(text, "\n")
		for i, line := range lines {
			lines[i] = strings.TrimSpace(line)
		}
		text = strings.Join(lines, "\n")
	}
	if cfg.RemoveEmptyLines {
		lines := strings.Split(text, "\n")
		filtered := make([]string, 0, len(lines))
		for _, line := range lines {
			if strings.TrimSpace(line) != "" {
				filtered = append(filtered, line)
			}
		}
		text = strings.Join(filtered, "\n")
	}
	if cfg.MergeSoftLineBreaks {
		lines := strings.Split(text, "\n")
		var merged []string
		var current strings.Builder
		for i, line := range lines {
			if current.Len() > 0 {
				current.WriteByte(' ')
			}
			current.WriteString(line)
			if i == len(lines)-1 || reSentenceEnd.MatchString(line) {
				merged = append(merged, current.String())
				current.Reset()
			}
		}
		text = strings.Join(merged, "\n")
	}
	return text
}
