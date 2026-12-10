package es_test

import (
	"strings"
	"testing"

	"github.com/SummerTea/yuwen/normalize"
	"github.com/SummerTea/yuwen/query"
	"github.com/SummerTea/yuwen/query/es"
	"github.com/SummerTea/yuwen/weight"
)

// Parity cases ported from upstream RAGFlow internal/service/nlp/query_builder_test.go.

type mockTok struct {
	seg map[string][]string
	fg  map[string][]string
}

func (m *mockTok) SegmentStrings(text string) []string {
	if s, ok := m.seg[text]; ok {
		return s
	}
	return strings.Fields(text)
}

func (m *mockTok) FineGrained(tokens []string) []string {
	var out []string
	for _, tk := range tokens {
		if f, ok := m.fg[tk]; ok {
			out = append(out, f...)
			continue
		}
		out = append(out, strings.Fields(tk)...)
	}
	return out
}

func (m *mockTok) Lookup(term string) (int, string, bool) {
	return 100, "n", true
}

type mockSyn map[string][]string

func (m mockSyn) Lookup(term string, topN int) []string {
	res := m[term]
	if topN > 0 && len(res) > topN {
		return res[:topN]
	}
	return res
}

func TestRAGFlowCompat_SubSpecialChar(t *testing.T) {
	tests := []struct {
		name     string
		input    string
		expected string
	}{
		{"No special chars", "hello world", "hello world"},
		{"Colon", "test: colon", `test\: colon`},
		{"Curly braces", "{braces}", `\{braces\}`},
		{"Slash", "path/to/file", `path\/to\/file`},
		{"Square brackets", "[brackets]", `\[brackets\]`},
		{"Hyphen", "a-b-c", `a\-b\-c`},
		{"Asterisk", "a*b", `a\*b`},
		{"Quote", `"quote"`, `\"quote\"`},
		{"Parentheses", "(parens)", `\(parens\)`},
		{"Pipe", "a|b", `a\|b`},
		{"Plus", "a+b", `a\+b`},
		{"Tilde", "~tilde", `\~tilde`},
		{"Caret", "^caret", `\^caret`},
		{"Multiple", `:{}/[]-*"()|+~^`, `\:\{\}\/\[\]\-\*\"\(\)\|\+\~\^`},
		{"Single quote removed", "it's", "its"},
		{"Question mark", "a?b", `a\?b`},
		{"Trim surrounding spaces", " x ", "x"},
		{"Quote stripped then trimmed", " ' x ' ", "x"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := es.EscapeTerm(tt.input); got != tt.expected {
				t.Errorf("EscapeTerm(%q) = %q, want %q", tt.input, got, tt.expected)
			}
		})
	}
}

func TestRAGFlowCompat_QuestionAndSynonymSanitization(t *testing.T) {
	tok := &mockTok{
		seg: map[string][]string{
			"安装软件":             {"安装", "软件"},
			"install software": {"install", "software"},
			"hello 世界":         {"hello", "世界"},
			"世界":               {"世界"},
			"cat-o'-nine-tails": {
				"cat-o'-nine-tails",
			},
			"'":        {"'"},
			"what?cat": {"what?cat"},
		},
	}
	calc, err := weight.NewCalculator(weight.Config{
		Tokenizer:          tok,
		DisableDefaultNER:  true,
		DisableDefaultStop: true,
	})
	if err != nil {
		t.Fatalf("NewCalculator failed: %v", err)
	}

	// 1. Standard ZH / EN / Mixed / Empty questions
	pBase, err := query.NewPlanner(query.PlannerConfig{Tokenizer: tok, Calculator: calc})
	if err != nil {
		t.Fatalf("NewPlanner failed: %v", err)
	}
	for _, tc := range []struct {
		text      string
		wantEmpty bool
	}{
		{"请问如何安装软件", false},
		{"How to install software", false},
		{"hello世界", false},
		{"", true},
	} {
		plan := pBase.Build(tc.text)
		q := es.Translate(plan, es.Config{})
		if tc.wantEmpty {
			if !plan.IsEmpty() || q.QueryString != "" {
				t.Fatalf("expected empty plan & ES query for %q, got %+v", tc.text, q)
			}
			continue
		}
		if q.QueryString == "" || len(q.Keywords) == 0 {
			t.Fatalf("expected non-empty ES query & keywords for %q, got %+v", tc.text, q)
		}
	}

	// 2. Single-quote stripping on WordNet-like English synonym "cat-o'-nine-tails" & "'"
	pQuote, err := query.NewPlanner(query.PlannerConfig{
		Tokenizer:  tok,
		Calculator: calc,
		Synonym: mockSyn{
			"cat": {"cat-o'-nine-tails", "'"},
		},
	})
	if err != nil {
		t.Fatalf("NewPlanner failed: %v", err)
	}
	planQ := pQuote.Build("black cat sleeping near warm fire", query.WithLanguage(normalize.LangEN))
	qQuote := es.Translate(planQ, es.Config{})
	if strings.Contains(qQuote.QueryString, "'") {
		t.Fatalf("QueryString contains single quote: %q", qQuote.QueryString)
	}
	if strings.Contains(qQuote.QueryString, `""`) {
		t.Fatalf("QueryString contains empty quoted synonym: %q", qQuote.QueryString)
	}
	if !strings.Contains(qQuote.QueryString, `"cat-o-nine-tails"`) {
		t.Fatalf("QueryString missing cleaned synonym: %q", qQuote.QueryString)
	}
	if strings.Contains(qQuote.QueryString, `\`) {
		t.Fatalf("QueryString should not backslash-escape hyphen in quoted synonym: %q", qQuote.QueryString)
	}

	// 3. Synonym containing "?" must stay cleanly quoted without backslash escaping
	pQMark, err := query.NewPlanner(query.PlannerConfig{
		Tokenizer:  tok,
		Calculator: calc,
		Synonym: mockSyn{
			"cat": {"what?cat"},
		},
	})
	if err != nil {
		t.Fatalf("NewPlanner failed: %v", err)
	}
	planQM := pQMark.Build("black cat sleeping near warm fire", query.WithLanguage(normalize.LangEN))
	qQMark := es.Translate(planQM, es.Config{})
	if !strings.Contains(qQMark.QueryString, `"what?cat"`) {
		t.Fatalf("QueryString missing quoted synonym with ?: %q", qQMark.QueryString)
	}
	if strings.Contains(qQMark.QueryString, `\?`) {
		t.Fatalf("QueryString unnecessarily backslash-escaped ? inside quotes: %q", qQMark.QueryString)
	}

	// 4. Paragraph query with TopN cap, trimmed spaces, empty keyword dropped
	paraPlan := pBase.BuildParagraph("", []string{"  hello ", "", " world ", "c", "d"}, 3)
	paraQ := es.Translate(paraPlan, es.Config{
		Fields: []query.FieldBoost{{Name: "title_tks", Boost: 2}},
	})
	if !strings.Contains(paraQ.QueryString, "hello") || !strings.Contains(paraQ.QueryString, "world") {
		t.Fatalf("Paragraph ES query unexpected: %+v", paraQ)
	}
	if len(paraQ.Fields) != 1 || paraQ.Fields[0] != "title_tks^2" {
		t.Fatalf("Paragraph ES fields = %v", paraQ.Fields)
	}
}
