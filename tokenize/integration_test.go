//go:build integration

package tokenize_test

import (
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/SummerTea/yuwen/tokenize"
)

func requireRealDictPath(t *testing.T) string {
	t.Helper()
	p := os.Getenv("YUWEN_TEST_HUQIE_TXT")
	if p == "" {
		t.Skip("YUWEN_TEST_HUQIE_TXT is not set; skipping integration test")
	}
	if _, err := os.Stat(p); err != nil {
		t.Fatalf("YUWEN_TEST_HUQIE_TXT=%q invalid: %v", p, err)
	}
	return p
}

func TestIntegrationRealHuqieDict(t *testing.T) {
	dictPath := requireRealDictPath(t)
	cachePath := filepath.Join(t.TempDir(), "huqie.trie")

	loadStart := time.Now()
	base, err := tokenize.New(tokenize.Config{
		DictPath:  dictPath,
		CachePath: cachePath,
	})
	if err != nil {
		t.Fatalf("New(%q) failed: %v", dictPath, err)
	}
	defer base.Close()
	t.Logf("initial huqie.txt load + cache build took %v", time.Since(loadStart))

	// Check realistic Chinese & mixed-language segmentation.
	tokens := base.Segment("RAGFlow 是一款基于深度文档理解的开源检索增强生成引擎，支持SIM卡和CNC设备手册。")
	texts := tokenize.Texts(tokens)
	t.Logf("segmented tokens: %v", texts)
	if len(texts) < 6 {
		t.Fatalf("unexpectedly few tokens: %v", texts)
	}
	if !slices.Contains(texts, "sim卡") && !slices.Contains(texts, "sim") {
		t.Logf("note: SIM卡 tokenized as %v", texts)
	}

	// Verify real dictionary lookups.
	for _, term := range []string{"人工智能", "sim卡", "CNC"} {
		freq, pos, ok := base.Lookup(term)
		if !ok || freq <= 0 || pos == "" {
			t.Fatalf("Lookup(%q) = (%d, %q, %v), want found in real huqie.txt", term, freq, pos, ok)
		}
	}

	// Fine-grained splitting.
	fg := base.FineGrainedText("检索增强生成系统")
	if len(fg) == 0 {
		t.Fatal("FineGrainedText returned empty slice")
	}

	// Reload from trie cache and verify identical output.
	cacheStart := time.Now()
	cached, err := tokenize.New(tokenize.Config{
		DictPath:  dictPath,
		CachePath: cachePath,
	})
	if err != nil {
		t.Fatalf("cached New failed: %v", err)
	}
	defer cached.Close()
	t.Logf("cached huqie.trie reload took %v", time.Since(cacheStart))

	if got := cached.SegmentStrings("自然语言处理与向量检索"); !slices.Equal(got, base.SegmentStrings("自然语言处理与向量检索")) {
		t.Fatalf("cached segmentation differed from uncached")
	}

	// Verify WithOverlay latency is fast (<500ms) on top of 555k-entry base trie.
	ovStart := time.Now()
	ov, err := base.WithOverlay(tokenize.Overlay{
		Add: []tokenize.WordEntry{
			{Word: "玄铁向量引擎", Freq: 50000, POS: "nz"},
		},
	})
	if err != nil {
		t.Fatalf("WithOverlay failed: %v", err)
	}
	ovDur := time.Since(ovStart)
	t.Logf("WithOverlay on real 555k base took %v", ovDur)
	if ovDur > 500*time.Millisecond {
		t.Fatalf("WithOverlay took too long: %v (>500ms)", ovDur)
	}

	if got := ov.SegmentStrings("使用玄铁向量引擎进行混合检索"); !slices.Contains(got, "玄铁向量引擎") {
		t.Fatalf("expected custom overlay word in %v", got)
	}
	_ = ov.Close()

	// Concurrent hot-reload stress on real 555k dictionary.
	var active atomic.Pointer[tokenize.Segmenter]
	firstOv, err := base.WithOverlay(tokenize.Overlay{
		Add: []tokenize.WordEntry{{Word: "玄铁向量引擎", Freq: 50000, POS: "nz"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	active.Store(firstOv)

	var stop atomic.Bool
	var wg sync.WaitGroup
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for !stop.Load() {
				cur := active.Load()
				if cur != nil {
					_ = cur.Segment("玄铁向量引擎支持PostgreSQL全文检索和Elasticsearch混合召回")
				}
			}
		}()
	}

	for i := 0; i < 5; i++ {
		next, err := base.WithOverlay(tokenize.Overlay{
			Add: []tokenize.WordEntry{{Word: "玄铁向量引擎", Freq: 50000 + i*10, POS: "nz"}},
		})
		if err != nil {
			stop.Store(true)
			wg.Wait()
			t.Fatal(err)
		}
		old := active.Swap(next)
		_ = old.Close()
	}

	stop.Store(true)
	wg.Wait()
	if cur := active.Swap(nil); cur != nil {
		_ = cur.Close()
	}
}

// TestIntegrationMultilingualLatinAndStemmerReset mirrors upstream
// internal/tokenizer/tokenizer_latin_test.go against the real huqie dictionary.
func TestIntegrationMultilingualLatinAndStemmerReset(t *testing.T) {
	dictPath := requireRealDictPath(t)
	seg, err := tokenize.New(tokenize.Config{
		DictPath: dictPath,
		PoolSize: 2,
	})
	if err != nil {
		t.Fatalf("New(%q) failed: %v", dictPath, err)
	}
	defer seg.Close()

	tests := []struct {
		lang  string
		input string
		want  string
	}{
		{"Vietnamese", "tôi đang học tiếng Việt", "tôi đang học tiếng việt"},
		{"Vietnamese", "TÔI ĐANG HỌC TIẾNG VIỆT", "tôi đang học tiếng việt"},
		{"Vietnamese", "ĐƯỜNG PHỐ HÀ NỘI", "đường phố hà nội"},
		{"Vietnamese", "ngày ngài", "ngày ngài"},
		{"Vietnamese", "thư ƠN ƯỚC", "thư ơn ước"},
		{"English", "naïve café Łódź știință", "naïve café łódź știință"},
		{"English", "中文 tiếng việt 学习", "中文 tiếng việt 学习"},
		{"French", "résumés cafés ÉQUIPE", "résum caf équip"},
		{"German", "Häuser Straße", "haus strass"},
		{"Portuguese", "ações", "açõ"},
	}
	for _, tc := range tests {
		got := tokenize.Join(seg.SegmentWithLanguage(tc.input, tc.lang))
		if got != tc.want {
			t.Errorf("SegmentWithLanguage(%s, %q) = %q, want %q", tc.lang, tc.input, got, tc.want)
		}
	}

	fine := seg.FineGrainedWithLanguage([]string{"中文", "ngày", "学习"}, "Vietnamese")
	if got := stringsJoin(fine); got != "中文 ngày 学习" {
		t.Errorf("FineGrainedWithLanguage(Vietnamese) = %q, want %q", got, "中文 ngày 学习")
	}

	posTokens := seg.SegmentWithLanguage("NGÀY", "Vietnamese")
	wantTokens := []tokenize.Token{{Text: "ngày", Start: 0, End: 5, POS: "", Freq: 0}}
	if !reflect.DeepEqual(posTokens, wantTokens) {
		t.Errorf("SegmentWithLanguage(Vietnamese, \"NGÀY\") = %+v, want %+v", posTokens, wantTokens)
	}

	// Pooled workers must reset diacritic folding & stemmer state between languages.
	const mixed = "bữa sáng running dogs"
	for _, prevLang := range []string{"Hungarian", "Finnish", "Czech"} {
		_ = seg.SegmentStringsWithLanguage(mixed, prevLang)
		got := tokenize.Join(seg.SegmentWithLanguage(mixed, "Vietnamese"))
		if got != "bữa sáng run dog" {
			t.Errorf("SegmentWithLanguage(Vietnamese) after %s = %q, want %q", prevLang, got, "bữa sáng run dog")
		}
	}
}

func TestIntegrationRealWordNetLemmatizer(t *testing.T) {
	dictPath := requireRealDictPath(t)
	wnDir := os.Getenv("YUWEN_TEST_WORDNET_DIR")
	if wnDir == "" {
		t.Skip("YUWEN_TEST_WORDNET_DIR is not set; skipping WordNet C++ integration test")
	}
	if fi, err := os.Stat(wnDir); err != nil || !fi.IsDir() {
		t.Fatalf("YUWEN_TEST_WORDNET_DIR=%q invalid: %v", wnDir, err)
	}

	loadStart := time.Now()
	seg, err := tokenize.New(tokenize.Config{
		DictPath:   dictPath,
		WordNetDir: wnDir,
	})
	if err != nil {
		t.Fatalf("New with WordNetDir=%q failed: %v", wnDir, err)
	}
	defer seg.Close()
	t.Logf("huqie + C++ WordNetDir load took %v", time.Since(loadStart))

	var wg sync.WaitGroup
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 20; i++ {
				tks := seg.SegmentStrings("The geese were running faster than the foxes in better databases")
				if len(tks) == 0 {
					t.Errorf("expected non-empty tokens")
				}
			}
		}()
	}
	wg.Wait()
}

func stringsJoin(parts []string) string {
	if len(parts) == 0 {
		return ""
	}
	out := parts[0]
	for _, p := range parts[1:] {
		out += " " + p
	}
	return out
}
