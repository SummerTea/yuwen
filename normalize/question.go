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
// RAGFlow internal/service/nlp/query_builder.go (RmWWW).

package normalize

import (
	"regexp"
	"strings"
)

var (
	reQuestionZH = regexp.MustCompile(`是*(?:怎么办|什么样的|什么时候|怎么样|咋样了|是不是|有没有|哪家|一下|那家|请问|啥样|何时|何地|何人|是否|多少|哪里|怎么|哪儿|如何|哪些|是啥|啥是|什么|啊|吗|呢|吧|咋|啥|呀|谁|哪位|哪个)是*`)
	reQuestionEN1 = regexp.MustCompile(`(?i)(?:^|\s)(?:what|who|how|which|where|why)(?:'re|'s)?(?:\s|$)`)
	reQuestionEN2 = regexp.MustCompile(`(?i)(?:^|\s)(?:'s|'re|is|are|were|was|do|does|did|don't|doesn't|didn't|has|have|be|there|you|me|your|my|mine|just|please|may|i|should|would|wouldn't|will|won't|done|go|for|with|so|the|a|an|by|i'm|it's|he's|she's|they|they're|you're|as|on|in|at|up|out|down|of|to|or|and|if)(?:\s|$)`)
)

// StripQuestionWords removes common Chinese and English interrogative phrases
// and query-level stopwords, iterating until convergence so adjacent stopwords
// are removed in a single call. If stripping removes everything, a trimmed copy
// of the original input is returned.
func StripQuestionWords(s string) string {
	original := strings.TrimSpace(s)
	if original == "" {
		return ""
	}

	cur := original
	for i := 0; i < 6; i++ {
		next := reQuestionZH.ReplaceAllString(cur, "")
		next = reQuestionEN1.ReplaceAllString(next, " ")
		next = reQuestionEN2.ReplaceAllString(next, " ")
		next = strings.Join(strings.Fields(next), " ")
		if next == cur {
			break
		}
		cur = next
		if cur == "" {
			return original
		}
	}
	if cur == "" {
		return original
	}
	return cur
}
