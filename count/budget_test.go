package count

import (
	"slices"
	"strings"
	"sync"
	"testing"
	"unicode/utf8"
)

func TestHeuristicCountAndMonotonicity(t *testing.T) {
	var zero Heuristic
	if zero.Count("") != 0 {
		t.Fatalf("empty count = %d, want 0", zero.Count(""))
	}
	if zero.Count("a") != 1 {
		t.Fatalf("single ascii count = %d, want 1", zero.Count("a"))
	}
	if got := zero.Count("你好世界"); got != 4 {
		t.Fatalf("4 CJK runes count = %d, want 4", got)
	}
	if got := zero.Count("abcdefgh"); got != 2 {
		t.Fatalf("8 ASCII runes count = %d, want 2", got)
	}

	custom := NewHeuristic(HeuristicConfig{CJKWeight: 1.5, ASCIIWeight: 0.5, OtherWeight: 1.0})
	text := "Hello, 世界! café 🚀"
	runes := []rune(text)
	prev := 0
	for i := 0; i <= len(runes); i++ {
		cur := custom.Count(string(runes[:i]))
		if cur < prev {
			t.Fatalf("non-monotonic at prefix %d: %d < %d", i, cur, prev)
		}
		prev = cur
	}

	trimmed := custom.TrimToLimit("你好世界朋友", 3)
	if trimmed != "你好" {
		t.Fatalf("TrimToLimit got %q, want %q", trimmed, "你好")
	}
}

func TestTrimToLimitSharedLogicAndNilCounter(t *testing.T) {
	runeCounter := &testRuneCounter{}
	cases := []struct {
		name  string
		text  string
		limit int
		want  string
	}{
		{"non-positive limit", "abc", 0, ""},
		{"negative limit", "abc", -1, ""},
		{"within limit", "abc", 5, "abc"},
		{"exact limit", "abcd", 4, "abcd"},
		{"over limit ascii", "abcdefgh", 4, "abcd"},
		{"multibyte rune safe", "中文测试文本", 3, "中文测"},
		{"empty text", "", 4, ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := TrimToLimit(runeCounter, tc.text, tc.limit)
			if got != tc.want {
				t.Errorf("TrimToLimit(%q, %d) = %q, want %q", tc.text, tc.limit, got, tc.want)
			}
			if !utf8.ValidString(got) {
				t.Errorf("result %q is not valid UTF-8", got)
			}
		})
	}

	halfCounter := &testFuncCounter{fn: func(s string) int { return (len([]rune(s)) + 1) / 2 }}
	if got := TrimToLimit(halfCounter, "abcdef", 2); got != "abcd" {
		t.Errorf("got %q, want abcd with injected half-count", got)
	}
	if got := TrimToLimit(nil, "你好世界", 2); got != "你好" {
		t.Errorf("nil counter fallback got %q, want 你好", got)
	}
}

func TestEmbeddingTokenLimit(t *testing.T) {
	if got := EmbeddingTokenLimit(0); got != 0 {
		t.Fatalf("EmbeddingTokenLimit(0) = %d", got)
	}
	if got := EmbeddingTokenLimit(1); got != 1 {
		t.Fatalf("EmbeddingTokenLimit(1) = %d", got)
	}
	if got := EmbeddingTokenLimit(30); got != 15 {
		t.Fatalf("EmbeddingTokenLimit(30) = %d, want 15", got)
	}
	if got := EmbeddingTokenLimit(40); got != 8 {
		t.Fatalf("EmbeddingTokenLimit(40) = %d, want 8", got)
	}
	if got := EmbeddingTokenLimit(8192); got != 8028 {
		t.Fatalf("EmbeddingTokenLimit(8192) = %d, want 8028", got)
	}
	if got := EmbeddingTokenLimit(512); got != 480 {
		t.Fatalf("EmbeddingTokenLimit(512) = %d, want 480", got)
	}
}

// Ported from RAGFlow internal/tokenizer/message_fit_test.go
func TestFitMessages_AllVariants(t *testing.T) {
	c := &testSpaceWordCounter{}

	t.Run("all_fits", func(t *testing.T) {
		msgs := []Message{{Role: "system", Content: "hello"}, {Role: "user", Content: "world"}}
		kept, idx, n := FitMessages(c, msgs, 100000)
		if n != 2 || len(kept) != 2 || !slices.Equal(idx, []int{0, 1}) {
			t.Fatalf("got kept=%+v idx=%v n=%d", kept, idx, n)
		}
	})

	t.Run("does_not_mutate_input", func(t *testing.T) {
		orig := []Message{
			{Role: "system", Content: strings.Repeat("s ", 500)},
			{Role: "user", Content: strings.Repeat("u ", 500)},
			{Role: "user", Content: "last"},
		}
		msgs := slices.Clone(orig)
		FitMessages(c, msgs, 100)
		if !slices.Equal(msgs, orig) {
			t.Fatalf("FitMessages mutated input")
		}
	})

	t.Run("step2_drops_middle", func(t *testing.T) {
		sysContent := strings.Repeat("x ", 200)
		msgs := []Message{
			{Role: "system", Content: sysContent},
			{Role: "user", Content: "middle"},
			{Role: "user", Content: "last"},
		}
		budget := c.Count(sysContent) + c.Count("last")
		kept, idx, n := FitMessages(c, msgs, budget)
		if n != budget || !slices.Equal(idx, []int{0, 2}) || kept[1].Content != "last" {
			t.Fatalf("step2 unexpected: kept=%+v idx=%v n=%d", kept, idx, n)
		}
	})

	t.Run("exact_budget", func(t *testing.T) {
		msgs := []Message{{Role: "system", Content: "abc"}, {Role: "user", Content: "def"}}
		kept, idx, n := FitMessages(c, msgs, 2)
		if n != 2 || !slices.Equal(idx, []int{0, 1}) || kept[0].Content != "abc" || kept[1].Content != "def" {
			t.Fatalf("exact budget mismatch: kept=%+v idx=%v n=%d", kept, idx, n)
		}
	})

	t.Run("no_system_keeps_only_last", func(t *testing.T) {
		msgs := []Message{
			{Role: "user", Content: strings.Repeat("a ", 300)},
			{Role: "assistant", Content: strings.Repeat("b ", 300)},
			{Role: "user", Content: "last"},
		}
		kept, idx, _ := FitMessages(c, msgs, 100)
		if !slices.Equal(idx, []int{2}) || len(kept) != 1 || kept[0].Content != "last" {
			t.Fatalf("no system mismatch: kept=%+v idx=%v", kept, idx)
		}
	})

	t.Run("system_only_messages", func(t *testing.T) {
		sys1 := strings.Repeat("s ", 800)
		sys2 := strings.Repeat("t ", 200)
		msgs := []Message{{Role: "system", Content: sys1}, {Role: "system", Content: sys2}}
		kept, idx, n := FitMessages(c, msgs, 500)
		if n == 0 || n > 500 || !slices.Equal(idx, []int{0, 1}) {
			t.Fatalf("system only mismatch: n=%d idx=%v", n, idx)
		}
		if c.Count(kept[0].Content) == 0 || c.Count(kept[1].Content) == 0 {
			t.Fatalf("a system message was emptied: %+v", kept)
		}
		if c.Count(kept[0].Content) >= c.Count(sys1) || c.Count(kept[1].Content) >= c.Count(sys2) {
			t.Fatalf("system messages not trimmed: %+v", kept)
		}
	})

	t.Run("trims_all_system_messages", func(t *testing.T) {
		sys1 := strings.Repeat("s ", 800)
		sys2 := strings.Repeat("t ", 200)
		msgs := []Message{
			{Role: "system", Content: sys1},
			{Role: "system", Content: sys2},
			{Role: "user", Content: "last"},
		}
		kept, idx, n := FitMessages(c, msgs, 500)
		if n > 500 || !slices.Equal(idx, []int{0, 1, 2}) || kept[2].Content != "last" {
			t.Fatalf("trims_all_system mismatch: n=%d idx=%v kept=%+v", n, idx, kept)
		}
		if c.Count(kept[0].Content) == 0 || c.Count(kept[1].Content) == 0 {
			t.Fatalf("a system message was emptied: %+v", kept)
		}
	})

	t.Run("step3_system_dominates", func(t *testing.T) {
		sysContent := strings.Repeat("a ", 800)
		userContent := strings.Repeat("b ", 100)
		msgs := []Message{{Role: "system", Content: sysContent}, {Role: "user", Content: userContent}}
		kept, idx, n := FitMessages(c, msgs, 500)
		if n > 500 || !slices.Equal(idx, []int{0, 1}) {
			t.Fatalf("system dominates mismatch: n=%d idx=%v", n, idx)
		}
		if c.Count(kept[1].Content) != c.Count(userContent) || c.Count(kept[0].Content) >= c.Count(sysContent) {
			t.Fatalf("unexpected preservation: %+v", kept)
		}
	})

	t.Run("step3_user_dominates", func(t *testing.T) {
		sysContent := strings.Repeat("a ", 150)
		userContent := strings.Repeat("b ", 800)
		msgs := []Message{{Role: "system", Content: sysContent}, {Role: "user", Content: userContent}}
		kept, idx, n := FitMessages(c, msgs, 500)
		if n > 500 || !slices.Equal(idx, []int{0, 1}) {
			t.Fatalf("user dominates mismatch: n=%d idx=%v", n, idx)
		}
		if c.Count(kept[0].Content) != c.Count(sysContent) || c.Count(kept[1].Content) >= c.Count(userContent) {
			t.Fatalf("unexpected preservation: %+v", kept)
		}
	})

	t.Run("step3_budget_filled_by_last", func(t *testing.T) {
		sysContent := strings.Repeat("a ", 3000)
		userContent := strings.Repeat("b ", 600)
		msgs := []Message{{Role: "system", Content: sysContent}, {Role: "user", Content: userContent}}
		kept, idx, n := FitMessages(c, msgs, 500)
		if n > 500 || !slices.Equal(idx, []int{0, 1}) || kept[0].Content != "" || c.Count(kept[1].Content) > 500 {
			t.Fatalf("budget filled by last mismatch: n=%d idx=%v kept=%+v", n, idx, kept)
		}
	})

	t.Run("single_message", func(t *testing.T) {
		msgs := []Message{{Role: "system", Content: strings.Repeat("x ", 1000)}}
		kept, idx, n := FitMessages(c, msgs, 100)
		if n == 0 || n > 100 || !slices.Equal(idx, []int{0}) {
			t.Fatalf("single message mismatch: n=%d idx=%v kept=%+v", n, idx, kept)
		}
	})

	t.Run("zero_budget_and_empty_and_nil_counter", func(t *testing.T) {
		msgs := []Message{{Role: "system", Content: "hello"}, {Role: "user", Content: "world"}}
		kept, idx, n := FitMessages(nil, msgs, 0)
		if n == 0 || len(kept) != 2 || !slices.Equal(idx, []int{0, 1}) {
			t.Fatalf("zero budget / nil counter mismatch: n=%d kept=%+v idx=%v", n, kept, idx)
		}
		if k, i, cnt := FitMessages(c, nil, 1000); k != nil || i != nil || cnt != 0 {
			t.Fatalf("empty msgs mismatch: %v %v %d", k, i, cnt)
		}
	})

	// Concurrency safety check on Heuristic.
	var h Heuristic
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 100; i++ {
				_ = h.Count("并发测试 heuristic token counter")
				_ = h.TrimToLimit("并发测试 heuristic token counter", 5)
			}
		}()
	}
	wg.Wait()
}

type testRuneCounter struct{}

func (testRuneCounter) Count(s string) int { return utf8.RuneCountInString(s) }
func (c testRuneCounter) TrimToLimit(s string, l int) string {
	return trimToRuneLimitByCount(s, l, c.Count)
}

type testFuncCounter struct{ fn func(string) int }

func (c *testFuncCounter) Count(s string) int { return c.fn(s) }
func (c *testFuncCounter) TrimToLimit(s string, l int) string {
	return trimToRuneLimitByCount(s, l, c.Count)
}

type testSpaceWordCounter struct{}

func (testSpaceWordCounter) Count(s string) int { return len(strings.Fields(s)) }
func (c testSpaceWordCounter) TrimToLimit(s string, l int) string {
	return trimToRuneLimitByCount(s, l, c.Count)
}
