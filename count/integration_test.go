//go:build integration

package count_test

import (
	"os"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/SummerTea/yuwen/chunk"
	"github.com/SummerTea/yuwen/count"
)

func openSource(t *testing.T, envKey string) count.Source {
	t.Helper()
	p := os.Getenv(envKey)
	if p == "" {
		t.Skipf("%s is not set; skipping integration test", envKey)
	}
	f, err := os.Open(p)
	if err != nil {
		t.Fatalf("open %s=%q: %v", envKey, p, err)
	}
	t.Cleanup(func() { _ = f.Close() })
	fi, err := f.Stat()
	if err != nil {
		t.Fatalf("stat %s=%q: %v", envKey, p, err)
	}
	return count.Source{Data: f, Size: fi.Size()}
}

func TestIntegrationTiktokenCL100KParity(t *testing.T) {
	src := openSource(t, "YUWEN_TEST_CL100K_TIKTOKEN")
	tk, err := count.NewTiktoken(count.TiktokenConfig{
		Source:   src,
		Encoding: count.TiktokenCL100K,
	})
	if err != nil {
		t.Fatalf("NewTiktoken: %v", err)
	}

	// Golden IDs generated offline from Python tiktoken 0.12.0 (cl100k_base).
	goldens := []struct {
		text string
		ids  []int32
	}{
		{"", nil},
		{"hello world", []int32{15339, 1917}},
		{"Hello, world! It's 2026.", []int32{9906, 11, 1917, 0, 1102, 596, 220, 2366, 21, 13}},
		{"a  b", []int32{64, 220, 293}},
		{"a   b", []int32{64, 256, 293}},
		{"a \n b", []int32{64, 720, 293}},
		{"a\n\nb", []int32{64, 271, 65}},
		{"a  \n", []int32{64, 2355}},
		{"a  \n  ", []int32{64, 2355, 256}},
		{"a\n ", []int32{64, 198, 220}},
		{"a  123", []int32{64, 220, 220, 4513}},
		{"1234567", []int32{4513, 10961, 22}},
		{"Don't STOP'S", []int32{8161, 956, 46637, 13575}},
		{"a 's", []int32{64, 364, 82}},
		{"foo! \nbar", []int32{8134, 0, 720, 2308}},
		{"foo!\n\nbar", []int32{8134, 2268, 2308}},
		{"   leading   trailing   ", []int32{256, 6522, 256, 28848, 262}},
		{"自然语言处理与PostgreSQL向量数据库检索！", []int32{37026, 61994, 73981, 78244, 55642, 58318, 4226, 60896, 70141, 33857, 75493, 98657, 52084, 6447}},
		{"Café naïve résumé 🚀🔥", []int32{34, 2642, 978, 95980, 588, 9517, 1264, 978, 11410, 248, 222, 9468, 242, 98}},
		{"aaaa", []int32{29558}},
		{strings.Repeat("a", 32), []int32{70540, 70540, 70540, 70540}},
		{strings.Repeat("ab", 100), func() []int32 {
			want := make([]int32, 100)
			for i := range want {
				want[i] = 370
			}
			return want
		}()},
		{"\t\t x", []int32{298, 865}},
		{"a\t\n b", []int32{64, 1602, 293}},
	}

	for _, g := range goldens {
		gotIDs := tk.Encode(g.text)
		if !slices.Equal(gotIDs, g.ids) {
			t.Fatalf("Encode(%q)\n  got : %v\n  want: %v", g.text, gotIDs, g.ids)
		}
		if gotCount := tk.Count(g.text); gotCount != len(g.ids) {
			t.Fatalf("Count(%q) = %d, want %d", g.text, gotCount, len(g.ids))
		}
		if decoded := tk.Decode(gotIDs); decoded != g.text {
			t.Fatalf("Decode(Encode(%q)) = %q", g.text, decoded)
		}
	}

	trimmed := tk.TrimToLimit("自然语言处理与PostgreSQL向量数据库检索！", 6)
	if tk.Count(trimmed) > 6 || trimmed == "" {
		t.Fatalf("TrimToLimit unexpected: %q (count=%d)", trimmed, tk.Count(trimmed))
	}

	msgs := []count.Message{
		{Role: "system", Content: "你是一个严格遵循文档事实的助手。"},
		{Role: "user", Content: strings.Repeat("历史对话上下文内容。", 15)},
		{Role: "user", Content: "请总结核心配置参数。"},
	}
	kept, keptIdx, total := count.FitMessages(tk, msgs, 28)
	if total > 28 || len(kept) != 2 || !slices.Equal(keptIdx, []int{0, 2}) {
		t.Fatalf("FitMessages unexpected: total=%d idx=%v kept=%+v", total, keptIdx, kept)
	}

	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 50; i++ {
				if tk.Count("自然语言处理与PostgreSQL向量数据库检索！") != 14 {
					t.Errorf("concurrent cl100k count mismatch")
					return
				}
			}
		}()
	}
	wg.Wait()
}

func TestIntegrationRealSentencePieceModelAndJSON(t *testing.T) {
	srcModel := openSource(t, "YUWEN_TEST_SPM_MODEL")
	spmModel, err := count.NewSentencePiece(count.SPMConfig{Source: srcModel})
	if err != nil {
		t.Fatalf("NewSentencePiece(model): %v", err)
	}
	if ab := spmModel.ArrayBytes(); ab == 0 || ab >= 16<<20 {
		t.Fatalf("unexpected double-array size: %d bytes", ab)
	} else {
		t.Logf("real SentencePiece .model double-array size: %.2f MiB (scores=%.2f MiB)",
			float64(ab)/(1024*1024), float64(spmModel.ScoresBytes())/(1024*1024))
	}

	sample := "自然语言处理与ＰｏｓｔｇｒｅＳＱＬ向量数据库检索！Café 🚀"
	toks := spmModel.Tokens(sample)
	cnt := spmModel.Count(sample)
	ids := spmModel.Encode(sample)
	if cnt == 0 || cnt != len(ids) || len(toks) != cnt {
		t.Fatalf("SentencePiece mismatch: count=%d len(ids)=%d len(toks)=%d toks=%v", cnt, len(ids), len(toks), toks)
	}
	t.Logf("SentencePiece tokens (%d): %v", cnt, toks)

	if trimmed := spmModel.TrimToLimit(sample, 6); spmModel.Count(trimmed) > 6 || trimmed == "" {
		t.Fatalf("SentencePiece TrimToLimit = %q (count=%d)", trimmed, spmModel.Count(trimmed))
	}

	// Compare against tokenizer.json in the same directory when provided.
	if os.Getenv("YUWEN_TEST_SPM_JSON") != "" {
		srcJSON := openSource(t, "YUWEN_TEST_SPM_JSON")
		spmJSON, err := count.NewSentencePiece(count.SPMConfig{Source: srcJSON})
		if err != nil {
			t.Fatalf("NewSentencePiece(json): %v", err)
		}
		for _, probe := range []string{
			"Hello world, this is a retrieval test.",
			"向量数据库检索支持中英文混合查询。",
			"Café naïve résumé",
		} {
			tModel := spmModel.Tokens(probe)
			tJSON := spmJSON.Tokens(probe)
			if !reflect.DeepEqual(tModel, tJSON) {
				t.Fatalf("SentencePiece .model vs tokenizer.json mismatch on %q:\n  model: %v\n  json : %v", probe, tModel, tJSON)
			}
		}
	}

	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 40; i++ {
				if spmModel.Count(sample) != cnt {
					t.Errorf("concurrent SPM count mismatch")
					return
				}
			}
		}()
	}
	wg.Wait()
}

func TestIntegrationRealWordPieceAndChunkCascade(t *testing.T) {
	wpSrc := openSource(t, "YUWEN_TEST_WORDPIECE_VOCAB")
	wp, err := count.NewWordPiece(count.WordPieceConfig{Source: wpSrc})
	if err != nil {
		t.Fatalf("NewWordPiece: %v", err)
	}

	toks := wp.Tokens("Hello, RAGFlow 向量数据库检索!")
	if len(toks) == 0 || wp.Count("Hello, RAGFlow 向量数据库检索!") != len(toks) {
		t.Fatalf("WordPiece unexpected tokens: %v", toks)
	}
	t.Logf("WordPiece tokens (%d): %v", len(toks), toks)

	if tr := wp.TrimToLimit("向量数据库检索性能调优实践指南", 5); wp.Count(tr) > 5 || tr == "" {
		t.Fatalf("WordPiece TrimToLimit = %q (count=%d)", tr, wp.Count(tr))
	}

	// End-to-end wiring: chunk.NewCascade driven by real counters (without chunk importing count).
	doc := `# 技术方案文档

## 1. 模型与词表选型

在多语种文档检索场景中，需要对长段落、Markdown 表格与代码块进行精确 Token 预算切分。这里补充一段较长的中文说明，用于触发级联分块器按照标题层级、表格线性化以及递归分隔符逐步拆解并回贴标题面包屑。

| 模型 | 类型 | 词表 |
| --- | --- | --- |
| cl100k_base | BPE | tiktoken |
| bge-m3 | Unigram | sentencepiece.bpe.model |
| bge-small-zh | WordPiece | vocab.txt |

## 2. 预算控制

确保每个分块在真实模型 Tokenizer 计数下均不超过上限预算。
`

	counters := []struct {
		name string
		c    count.Counter
		cap  int
	}{
		{"wordpiece", wp, 48},
	}
	if os.Getenv("YUWEN_TEST_CL100K_TIKTOKEN") != "" {
		tk, err := count.NewTiktoken(count.TiktokenConfig{Source: openSource(t, "YUWEN_TEST_CL100K_TIKTOKEN")})
		if err != nil {
			t.Fatal(err)
		}
		counters = append(counters, struct {
			name string
			c    count.Counter
			cap  int
		}{"tiktoken", tk, 48})
	}
	if os.Getenv("YUWEN_TEST_SPM_MODEL") != "" {
		spm, err := count.NewSentencePiece(count.SPMConfig{Source: openSource(t, "YUWEN_TEST_SPM_MODEL")})
		if err != nil {
			t.Fatal(err)
		}
		counters = append(counters, struct {
			name string
			c    count.Counter
			cap  int
		}{"sentencepiece", spm, 48})
	}

	for _, tc := range counters {
		t.Run("cascade_"+tc.name, func(t *testing.T) {
			pipe := chunk.NewCascade(chunk.CascadeConfig{
				Size:    tc.cap,
				Overlap: 8,
				Counter: tc.c,
			})
			chunks := pipe.Chunk(doc)
			if len(chunks) < 3 {
				t.Fatalf("expected >= 3 cascade chunks, got %d", len(chunks))
			}
			for i, ch := range chunks {
				if ch.Size > tc.cap {
					t.Fatalf("%s chunk %d exceeded token cap %d: size=%d text=%q", tc.name, i, tc.cap, ch.Size, ch.Text)
				}
			}
		})
	}
}
