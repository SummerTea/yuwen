package tokenize_test

import (
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/SummerTea/yuwen/tokenize"
)

func writeFixtureDict(t *testing.T, dir string, lines []string) string {
	t.Helper()
	p := filepath.Join(dir, "huqie.txt")
	content := strings.Join(lines, "\n") + "\n"
	if err := os.WriteFile(p, []byte(content), 0o600); err != nil {
		t.Fatalf("write fixture dict: %v", err)
	}
	return p
}

func defaultFixtureLines() []string {
	return []string{
		"自然 500 n",
		"语言 600 n",
		"处理 400 v",
		"自然语言 1200 nz",
		"自然语言处理 2000 nz",
		"向量 300 n",
		"检索 350 v",
		"人工 200 n",
		"智能 250 n",
		"人工智能 1500 n",
		"CNC 100 n",
		"SIM卡 50 n",
		"\u00a0\u00a0 3 nr", // mirrors real huqie.txt U+00A0 token lines
	}
}

func TestNewValidationErrors(t *testing.T) {
	if _, err := tokenize.New(tokenize.Config{}); !errors.Is(err, tokenize.ErrNoDict) {
		t.Fatalf("expected ErrNoDict, got %v", err)
	}

	if _, err := tokenize.New(tokenize.Config{DictPath: filepath.Join(t.TempDir(), "missing.txt")}); !errors.Is(err, tokenize.ErrBadDict) {
		t.Fatalf("expected ErrBadDict for missing file, got %v", err)
	}

	emptyDir := t.TempDir()
	if _, err := tokenize.New(tokenize.Config{DictPath: emptyDir}); !errors.Is(err, tokenize.ErrBadDict) {
		t.Fatalf("expected ErrBadDict for empty dir, got %v", err)
	}

	dictFile := writeFixtureDict(t, t.TempDir(), []string{"badline_without_fields"})
	if _, err := tokenize.New(tokenize.Config{DictPath: dictFile}); !errors.Is(err, tokenize.ErrBadDict) {
		t.Fatalf("expected ErrBadDict for malformed dict line, got %v", err)
	}

	validDict := writeFixtureDict(t, t.TempDir(), defaultFixtureLines())
	if _, err := tokenize.New(tokenize.Config{
		DictPath:  validDict,
		OpenCCDir: filepath.Join(t.TempDir(), "missing_opencc"),
	}); !errors.Is(err, tokenize.ErrBadDict) {
		t.Fatalf("expected ErrBadDict for missing OpenCCDir, got %v", err)
	}
}

func TestSegmentAndMetadata(t *testing.T) {
	// Test resolving via <dir>/rag/huqie.txt.
	rootDir := t.TempDir()
	ragDir := filepath.Join(rootDir, "rag")
	if err := os.MkdirAll(ragDir, 0o755); err != nil {
		t.Fatal(err)
	}
	writeFixtureDict(t, ragDir, defaultFixtureLines())

	seg, err := tokenize.New(tokenize.Config{DictPath: rootDir})
	if err != nil {
		t.Fatalf("New(%q) failed: %v", rootDir, err)
	}
	defer seg.Close()

	// Verify pure in-memory build wrote no cache files.
	if _, err := os.Stat(filepath.Join(ragDir, "huqie.trie")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected no trie cache file when CachePath is empty")
	}

	input := "自然语言处理与向量检索 Vector Searching"
	tokens := seg.Segment(input)
	if len(tokens) == 0 {
		t.Fatal("Segment returned no tokens")
	}

	texts := tokenize.Texts(tokens)
	for _, want := range []string{"自然语言处理", "向量", "检索", "vector", "search"} {
		if !slices.Contains(texts, want) {
			t.Fatalf("expected token %q in %v", want, texts)
		}
	}

	if got := tokenize.Join(tokens); got != strings.Join(texts, " ") {
		t.Fatalf("Join mismatch: %q vs %q", got, strings.Join(texts, " "))
	}

	// Offsets must remain valid UTF-8 byte ranges within input.
	for _, tk := range tokens {
		if tk.Start < 0 || tk.End < tk.Start || tk.End > len(input) {
			t.Fatalf("invalid token bounds %+v for input len %d", tk, len(input))
		}
	}

	// Verify dictionary POS & Freq propagation on known terms.
	var foundNLP bool
	for _, tk := range tokens {
		if tk.Text == "自然语言处理" {
			foundNLP = true
			if tk.POS != "nz" {
				t.Fatalf("expected POS=nz for 自然语言处理, got %q", tk.POS)
			}
			if tk.Freq <= 0 {
				t.Fatalf("expected positive Freq for 自然语言处理, got %d", tk.Freq)
			}
		}
	}
	if !foundNLP {
		t.Fatal("did not find 自然语言处理 token")
	}

	// Verify SegmentStrings agrees with Segment texts.
	if ss := seg.SegmentStrings(input); !slices.Equal(ss, texts) {
		t.Fatalf("SegmentStrings=%v != Segment texts=%v", ss, texts)
	}

	// Verify case-insensitive Lookup / Freq / Tag on uppercase dictionary entries.
	for _, term := range []string{"CNC", "cnc", "SIM卡", "sim卡"} {
		freq, pos, ok := seg.Lookup(term)
		if !ok || freq <= 0 || pos != "n" {
			t.Fatalf("Lookup(%q) = (%d, %q, %v), want positive freq, pos=n, ok=true", term, freq, pos, ok)
		}
	}
	if freq, pos, ok := seg.Lookup("不存在的词条"); ok || freq != 0 || pos != "" {
		t.Fatalf("OOV Lookup returned (%d, %q, %v), want (0, \"\", false)", freq, pos, ok)
	}

	// Fine-grained decomposition splits compound words.
	fg := seg.FineGrainedText("自然语言处理")
	if len(fg) < 2 {
		t.Fatalf("expected FineGrainedText(\"自然语言处理\") to split into multiple tokens, got %v", fg)
	}
}

func TestCacheRoundTrip(t *testing.T) {
	dir := t.TempDir()
	dictFile := writeFixtureDict(t, dir, defaultFixtureLines())
	cacheFile := filepath.Join(dir, "huqie.trie")

	seg1, err := tokenize.New(tokenize.Config{
		DictPath:  dictFile,
		CachePath: cacheFile,
	})
	if err != nil {
		t.Fatalf("initial New with CachePath failed: %v", err)
	}
	wantTokens := seg1.Segment("自然语言处理 CNC")
	_ = seg1.Close()

	if _, err := os.Stat(cacheFile); err != nil {
		t.Fatalf("expected cache file %s: %v", cacheFile, err)
	}
	if _, err := os.Stat(cacheFile + ".pos"); err != nil {
		t.Fatalf("expected paired pos cache file %s.pos: %v", cacheFile, err)
	}

	// Reload using cache (paired .pos preserves exact POS mapping).
	seg2, err := tokenize.New(tokenize.Config{
		DictPath:  dictFile,
		CachePath: cacheFile,
	})
	if err != nil {
		t.Fatalf("cached New failed: %v", err)
	}
	defer seg2.Close()

	gotTokens := seg2.Segment("自然语言处理 CNC")
	if !slices.Equal(gotTokens, wantTokens) {
		t.Fatalf("cached Segment=%+v != uncached=%+v", gotTokens, wantTokens)
	}
}

func TestWithOverlayAddRemoveChainAndValidation(t *testing.T) {
	dictFile := writeFixtureDict(t, t.TempDir(), defaultFixtureLines())
	base, err := tokenize.New(tokenize.Config{DictPath: dictFile})
	if err != nil {
		t.Fatalf("New failed: %v", err)
	}
	defer base.Close()

	// Before overlay, "向量检索" splits into ["向量", "检索"].
	if got := base.SegmentStrings("向量检索"); !slices.Equal(got, []string{"向量", "检索"}) {
		t.Fatalf("base SegmentStrings(\"向量检索\") = %v, want [向量 检索]", got)
	}

	// Invalid overlay checks.
	if _, err := base.WithOverlay(tokenize.Overlay{
		Add: []tokenize.WordEntry{{Word: "", Freq: 100, POS: "n"}},
	}); !errors.Is(err, tokenize.ErrInvalidOverlay) {
		t.Fatalf("expected ErrInvalidOverlay for empty word, got %v", err)
	}
	if _, err := base.WithOverlay(tokenize.Overlay{
		Add: []tokenize.WordEntry{{Word: "测试", Freq: 0, POS: "n"}},
	}); !errors.Is(err, tokenize.ErrInvalidOverlay) {
		t.Fatalf("expected ErrInvalidOverlay for zero freq, got %v", err)
	}

	// Add a new multi-char domain term with new POS tag, and mask "人工智能".
	ov1, err := base.WithOverlay(tokenize.Overlay{
		Add: []tokenize.WordEntry{
			{Word: "向量检索", Freq: 50000, POS: "custom_tech"},
		},
		Remove:        []string{"人工智能"},
		NormalizeFreq: true,
	})
	if err != nil {
		t.Fatalf("WithOverlay ov1 failed: %v", err)
	}

	if got := ov1.SegmentStrings("向量检索"); !slices.Equal(got, []string{"向量检索"}) {
		t.Fatalf("ov1 SegmentStrings(\"向量检索\") = %v, want [向量检索]", got)
	}
	if freq, pos, ok := ov1.Lookup("向量检索"); !ok || freq <= 0 || pos != "custom_tech" {
		t.Fatalf("ov1 Lookup(\"向量检索\") = (%d, %q, %v), want positive freq, pos=custom_tech", freq, pos, ok)
	}
	if freq, pos, ok := ov1.Lookup("人工智能"); ok || freq != 0 || pos != "" {
		t.Fatalf("ov1 masked 人工智能 Lookup = (%d, %q, %v), want OOV", freq, pos, ok)
	}
	if got := ov1.SegmentStrings("人工智能"); !slices.Equal(got, []string{"人工", "智能"}) {
		t.Fatalf("ov1 SegmentStrings(\"人工智能\") = %v, want [人工 智能]", got)
	}

	// Chain another overlay on ov1, then immediately close ov1.
	// ov2 must retain ov1's additions while adding its own, and not dangle after ov1.Close().
	ov2, err := ov1.WithOverlay(tokenize.Overlay{
		Add: []tokenize.WordEntry{
			{Word: "人工智能", Freq: 9000, POS: "n"}, // un-mask previously removed word
			{Word: "知识图谱", Freq: 8000, POS: "nz"},
		},
	})
	if err != nil {
		t.Fatalf("WithOverlay ov2 failed: %v", err)
	}
	_ = ov1.Close()
	defer ov2.Close()

	// After closing ov1, ov1's WithOverlay must return ErrClosed and Segment must return nil safely.
	if _, err := ov1.WithOverlay(tokenize.Overlay{}); !errors.Is(err, tokenize.ErrClosed) {
		t.Fatalf("expected ErrClosed on closed segmenter, got %v", err)
	}
	if got := ov1.Segment("向量检索"); got != nil {
		t.Fatalf("expected nil from closed Segment, got %v", got)
	}

	if got := ov2.SegmentStrings("向量检索人工智能知识图谱"); !slices.Equal(got, []string{"向量检索", "人工智能", "知识图谱"}) {
		t.Fatalf("ov2 chained segmentation = %v, want [向量检索 人工智能 知识图谱]", got)
	}
}

func TestNormalizeWordFreq(t *testing.T) {
	in := []tokenize.WordEntry{
		{Word: "low", Freq: 10, POS: "n"},
		{Word: "mid", Freq: 55, POS: "n"},
		{Word: "high", Freq: 100, POS: "n"},
	}
	out := tokenize.NormalizeWordFreq(in, 1, 1000)
	if len(out) != 3 || out[0].Freq != 1 || out[1].Freq != 500 || out[2].Freq != 1000 {
		t.Fatalf("unexpected normalized freqs: %+v", out)
	}
	// Equal frequencies map to maxFreq.
	eq := tokenize.NormalizeWordFreq([]tokenize.WordEntry{
		{Word: "a", Freq: 42, POS: "n"},
		{Word: "b", Freq: 42, POS: "v"},
	}, 1, 500)
	if eq[0].Freq != 500 || eq[1].Freq != 500 {
		t.Fatalf("equal freq normalization got %+v, want both 500", eq)
	}
}

func TestLanguageFoldingAndStemming(t *testing.T) {
	dictFile := writeFixtureDict(t, t.TempDir(), defaultFixtureLines())
	seg, err := tokenize.New(tokenize.Config{DictPath: dictFile})
	if err != nil {
		t.Fatalf("New failed: %v", err)
	}
	defer seg.Close()

	eng := seg.SegmentStringsWithLanguage("running", "English")
	svk := seg.SegmentStringsWithLanguage("running", "Slovak")
	if !slices.Equal(eng, []string{"run"}) {
		t.Fatalf("English stem(\"running\") = %v, want [run]", eng)
	}
	if !slices.Equal(svk, []string{"running"}) {
		t.Fatalf("Slovak(\"running\") = %v, want [running] (stemming disabled)", svk)
	}

	// Worker language state must be reset back to default ("English") after return to pool.
	engAgain := seg.SegmentStrings("running")
	if !slices.Equal(engAgain, []string{"run"}) {
		t.Fatalf("default language after Slovak call = %v, want [run]", engAgain)
	}
}

func TestHotReloadConcurrencyRace(t *testing.T) {
	dictFile := writeFixtureDict(t, t.TempDir(), defaultFixtureLines())
	base, err := tokenize.New(tokenize.Config{
		DictPath: dictFile,
		PoolSize: 4,
	})
	if err != nil {
		t.Fatalf("New failed: %v", err)
	}
	defer base.Close()

	initial, err := base.WithOverlay(tokenize.Overlay{
		Add: []tokenize.WordEntry{{Word: "向量检索", Freq: 3000, POS: "n"}},
	})
	if err != nil {
		t.Fatalf("initial WithOverlay failed: %v", err)
	}

	var active atomic.Pointer[tokenize.Segmenter]
	active.Store(initial)

	var stop atomic.Bool
	var wg sync.WaitGroup

	// 8 concurrent reader goroutines calling Segment, SegmentStrings, FineGrained, Lookup.
	for r := 0; r < 8; r++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for !stop.Load() {
				cur := active.Load()
				if cur == nil {
					continue
				}
				switch id % 4 {
				case 0:
					tks := cur.Segment("自然语言处理与向量检索系统")
					_ = tokenize.Texts(tks)
				case 1:
					_ = cur.SegmentStrings("人工智能向量检索 CNC")
				case 2:
					_ = cur.FineGrainedText("自然语言处理")
				case 3:
					_, _, _ = cur.Lookup("向量检索")
				}
			}
		}(r)
	}

	// Writer performs 20 atomic hot-reloads + immediate Close() on the old snapshot.
	for round := 0; round < 20; round++ {
		ov := tokenize.Overlay{
			Add: []tokenize.WordEntry{
				{Word: "向量检索", Freq: 3000 + round*100, POS: "n"},
				{Word: "热更新词", Freq: 5000, POS: "nz"},
			},
		}
		if round%2 == 1 {
			ov.Remove = []string{"人工智能"}
		}
		next, err := base.WithOverlay(ov)
		if err != nil {
			stop.Store(true)
			wg.Wait()
			t.Fatalf("round %d WithOverlay failed: %v", round, err)
		}
		old := active.Swap(next)
		_ = old.Close()
	}

	stop.Store(true)
	wg.Wait()

	final := active.Swap(nil)
	if final != nil {
		_ = final.Close()
	}
}
