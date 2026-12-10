package chunk

import (
	"reflect"
	"strings"
	"sync"
	"testing"
	"unicode/utf8"

	"github.com/SummerTea/yuwen/normalize"
)

func chunkTexts(chunks []Chunk) []string {
	out := make([]string, len(chunks))
	for i, c := range chunks {
		out[i] = c.Text
	}
	return out
}

func TestPreprocess(t *testing.T) {
	in := "  第一行  \r\n\r\n  第二行没有句号  \r  第三行结束。  \n  \n  第四行  "
	got := Preprocess(in, PreprocessConfig{
		NormalizeNewlines:   true,
		StripWhitespace:     true,
		RemoveEmptyLines:    true,
		MergeSoftLineBreaks: true,
	})
	want := "第一行 第二行没有句号 第三行结束。\n第四行"
	if got != want {
		t.Fatalf("Preprocess = %q, want %q", got, want)
	}
	if Preprocess("", PreprocessConfig{NormalizeNewlines: true}) != "" {
		t.Fatal("empty input should return empty")
	}
}

// Ported from RAGFlow internal/parser/chunk/split_test.go
func TestLengthChunker_RAGFlowParityAndCustomCounter(t *testing.T) {
	c1 := NewLength(LengthConfig{Size: 4})
	chunks1 := c1.Chunk("abcdefghij")
	if got, want := chunkTexts(chunks1), []string{"abcd", "efgh", "ij"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("basic windowing = %v, want %v", got, want)
	}
	for i, ch := range chunks1 {
		if ch.Index != i || ch.Size != utf8.RuneCountInString(ch.Text) || "abcdefghij"[ch.Start:ch.End] != ch.Text {
			t.Fatalf("chunk %d invalid metadata: %+v", i, ch)
		}
	}

	c2 := NewLength(LengthConfig{Size: 4, Overlap: 2})
	if got, want := chunkTexts(c2.Chunk("abcdefg")), []string{"abcd", "cdef", "efg"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("overlap windowing = %v, want %v", got, want)
	}

	c3 := NewLength(LengthConfig{Size: 3, Overlap: 9})
	chunks3 := c3.Chunk("abcde")
	if len(chunks3) == 0 || chunks3[0].Text != "abc" || !strings.HasSuffix("abcde", chunks3[len(chunks3)-1].Text) {
		t.Fatalf("clamped overlap invalid: %+v", chunks3)
	}

	c4 := NewLength(LengthConfig{Size: 2})
	if got, want := chunkTexts(c4.Chunk("你好世界朋友")), []string{"你好", "世界", "朋友"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("rune-aware CJK = %v, want %v", got, want)
	}

	if NewLength(LengthConfig{Size: 4}).Chunk("") != nil {
		t.Fatal("empty input should return nil")
	}

	// Custom counter (e.g. byte length / token counter)
	byteCounter := CounterFunc(func(s string) int { return len(s) })
	c5 := NewLength(LengthConfig{Size: 6, Overlap: 3, Counter: byteCounter})
	cjk := "你好世界" // 12 UTF-8 bytes -> size 6 = 2 CJK chars, overlap 3 = 1 char
	chunks5 := c5.Chunk(cjk)
	if got, want := chunkTexts(chunks5), []string{"你好", "好世", "世界"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("custom counter windowing = %v, want %v", got, want)
	}
}

func TestSentenceAndParagraphChunkers(t *testing.T) {
	sc := NewSentence(SentenceConfig{KeepDelimiter: true})
	txt := "Version 3.14 is out. 这是一个测试！真的吗？是的\n下一行"
	got := sc.Chunk(txt)
	want := []string{"Version 3.14 is out.", "这是一个测试！", "真的吗？", "是的\n", "下一行"}
	if !reflect.DeepEqual(chunkTexts(got), want) {
		t.Fatalf("Sentence(KeepDelimiter=true) = %#v, want %#v", chunkTexts(got), want)
	}
	for _, ch := range got {
		if txt[ch.Start:ch.End] != ch.Text {
			t.Fatalf("Sentence offset mismatch: %q vs %q", txt[ch.Start:ch.End], ch.Text)
		}
	}

	scPack := NewSentence(SentenceConfig{KeepDelimiter: true, MaxSize: 25})
	packed := scPack.Chunk("第一句很短。 第二句也很短。 第三句超过了长度限制测试一下。")
	if len(packed) != 2 {
		t.Fatalf("expected 2 packed chunks, got %d: %+v", len(packed), packed)
	}

	pcSingle := NewParagraph(ParagraphConfig{})
	p1 := pcSingle.Chunk(" 第一段 \n\n  \n 第二段\n")
	if got, want := chunkTexts(p1), []string{"第一段", "第二段"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("Paragraph single newline = %v, want %v", got, want)
	}
	for i, ch := range p1 {
		if ch.Index != i || (" 第一段 \n\n  \n 第二段\n")[ch.Start:ch.End] != ch.Text {
			t.Fatalf("Paragraph single offset mismatch: %+v", ch)
		}
	}

	pcDouble := NewParagraph(ParagraphConfig{DoubleNewline: true})
	p2 := pcDouble.Chunk("第一段第一行\n第一段第二行\n\n第二段")
	if got, want := chunkTexts(p2), []string{"第一段第一行\n第一段第二行", "第二段"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("Paragraph double newline = %v, want %v", got, want)
	}
}

// Ported from RAGFlow internal/parser/chunk/delim_test.go
func TestDelimiterHelpersAndChunker(t *testing.T) {
	if HasWrappedDelimiter("") || HasWrappedDelimiter("!;") || !HasWrappedDelimiter("`##`") || !HasWrappedDelimiter("\n`##`;") {
		t.Fatal("HasWrappedDelimiter mismatch")
	}
	if got, want := ParseDelimiters("\n!?;。；！？`---`"), []string{"\n", "!", "?", ";", "。", "；", "！", "？", "`---`"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("ParseDelimiters = %#v, want %#v", got, want)
	}
	if CompileDelimiterPattern(nil, true) != nil {
		t.Fatal("nil delims should return nil")
	}
	if pat := CompileDelimiterPattern([]string{"`##`", "`#`"}, false); pat == nil || pat.FindString("###") != "##" {
		t.Fatalf("longest-first wrapped mismatch: %v", pat)
	}
	if CompileDelimiterPattern([]string{"\n", "!"}, false) != nil {
		t.Fatal("keepBare=false should ignore bare entries")
	}
	if pat := CompileDelimiterPattern([]string{". ", "`###`", "#"}, true); pat == nil || pat.String() != `###|\. |#` {
		t.Fatalf("keepBare=true mismatch: %v", pat)
	}
	if pat := CompileDelimiterPattern([]string{"#", "`#`"}, true); pat == nil || pat.String() != "#" {
		t.Fatalf("dedup mismatch: %v", pat)
	}
	if pat := CompileDelimiterPattern([]string{"。", "###"}, true); pat == nil || pat.String() != `###|。` {
		t.Fatalf("rune-count ordering mismatch: %v", pat)
	}
	if got, want := CustomDelimiterPrefixes([]string{"\n", "`问：`", "`##`"}), []string{"问：", "##"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("CustomDelimiterPrefixes = %#v, want %#v", got, want)
	}

	dc := NewDelimiter(DelimiterConfig{Raw: "\n`---`;"})
	got := dc.Chunk("块一\n仍属于块一---块二;仍属于块二---块三")
	if want := []string{"块一\n仍属于块一", "块二;仍属于块二", "块三"}; !reflect.DeepEqual(chunkTexts(got), want) {
		t.Fatalf("DelimiterChunker wrapped raw = %v, want %v", chunkTexts(got), want)
	}
	dcBare := NewDelimiter(DelimiterConfig{Delimiters: []string{"###", "#"}})
	if gotBare := chunkTexts(dcBare.Chunk("a###b#c")); !reflect.DeepEqual(gotBare, []string{"a", "b", "c"}) {
		t.Fatalf("DelimiterChunker bare = %v, want [a b c]", gotBare)
	}
}

func TestRecursiveChunker(t *testing.T) {
	rc := NewRecursive(RecursiveConfig{Size: 15, Overlap: 3, KeepSeparator: true})
	txt := "第一段话很短。\n\n第二段非常非常非常长，超过十五个字符限制。第三句也不算太短。"
	chunks := rc.Chunk(txt)
	if len(chunks) < 3 {
		t.Fatalf("expected >= 3 recursive chunks, got %d: %+v", len(chunks), chunks)
	}
	for _, c := range chunks {
		if c.Size > 15 {
			t.Fatalf("recursive chunk exceeded size 15: size=%d text=%q", c.Size, c.Text)
		}
	}
}

func TestMarkdownHeaderChunker(t *testing.T) {
	md := `Title One
=========

Intro paragraph.

## Sub A

` + "```markdown\n# Fake Header Inside Code\n---\n```" + `

Body A line 1.

## Sub B

Body B is quite long and detailed so it forces splitting or grouping cleanly across sections.
`
	if got := CountMarkdownHeadings(md); got != 3 {
		t.Fatalf("CountMarkdownHeadings = %d, want 3 (must ignore fake code header)", got)
	}
	converted := ConvertSetextHeadings(md)
	if !strings.HasPrefix(converted, "# Title One\n") {
		t.Fatalf("ConvertSetextHeadings failed: %q", converted)
	}

	mc := NewMarkdown(MarkdownConfig{Size: 90})
	chunks := mc.Chunk(md)
	if len(chunks) < 2 {
		t.Fatalf("expected >= 2 markdown chunks, got %d: %+v", len(chunks), chunks)
	}
	foundBreadcrumb := false
	for _, c := range chunks {
		if len(c.Headers) > 0 && c.Headers[0] == "# Title One" {
			foundBreadcrumb = true
		}
		if strings.Contains(c.Text, "# Fake Header Inside Code") {
			// Must remain inside code block chunk, never promoted to Headers.
			for _, h := range c.Headers {
				if strings.Contains(h, "Fake Header") {
					t.Fatalf("code fence header leaked into Headers: %v", c.Headers)
				}
			}
		}
	}
	if !foundBreadcrumb {
		t.Fatalf("expected ancestor breadcrumb '# Title One' in chunks: %+v", chunks)
	}
}

func TestBulletChunker(t *testing.T) {
	legal := `第一章 总则
第一条 本法旨在规范数据处理活动，保障数据安全，促进数据开发利用。
第二条 在中华人民共和国境内开展数据处理活动及其安全监管适用本法。
第二章 数据安全与发展
第三条 国家坚持维护数据安全和促进数据开发利用并重的原则。`

	style, cnt, ok := DetectBulletStyle(legal)
	if !ok || cnt < 4 || (style != BulletChineseLegal && style != BulletOfficial) {
		t.Fatalf("DetectBulletStyle(legal) = (%q, %d, %v)", style, cnt, ok)
	}

	bc := NewBullet(BulletConfig{Size: 45})
	chunks := bc.Chunk(legal)
	if len(chunks) < 3 {
		t.Fatalf("expected >= 3 bullet chunks, got %d: %+v", len(chunks), chunks)
	}

	// False positives rejected by notBullet
	nonBullet := "0 是起点\n10 20个苹果\n1..100 范围\n普通正文内容"
	if _, _, isStruct := DetectBulletStyle(nonBullet); isStruct {
		t.Fatalf("non-bullet text falsely detected as structured")
	}
}

func TestMarkdownTableParserAndKV(t *testing.T) {
	doc := `前置说明。

| 模型 | 参数量 | 上下文\|窗口 |
| :--- | :---: | ---: |
| Qwen3 | 0.6B | 32K\|64K |
| BGE-M3 | 560M | 8192 |

` + "```markdown\n| Fake | Col |\n| --- | --- |\n| 1 | 2 |\n```" + `

无外竖线表格：
Name | Score
--- | ---
Alice | 95

后置说明。`

	tables := ParseMarkdownTables(doc)
	if len(tables) != 2 {
		t.Fatalf("ParseMarkdownTables got %d tables, want 2 (ignoring code fence)", len(tables))
	}
	if !reflect.DeepEqual(tables[0].Headers, []string{"模型", "参数量", "上下文|窗口"}) {
		t.Fatalf("table 0 headers = %#v", tables[0].Headers)
	}
	if !reflect.DeepEqual(tables[0].Rows[0], []string{"Qwen3", "0.6B", "32K|64K"}) {
		t.Fatalf("table 0 row 0 = %#v", tables[0].Rows[0])
	}

	kv := MarkdownTablesToKV(doc)
	if !strings.Contains(kv, "模型:Qwen3;参数量:0.6B;上下文|窗口:32K|64K") {
		t.Fatalf("MarkdownTablesToKV missing table 0 row: %s", kv)
	}
	if !strings.Contains(kv, "Name:Alice;Score:95") {
		t.Fatalf("MarkdownTablesToKV missing non-outer-pipe table row: %s", kv)
	}
	if !strings.Contains(kv, "| Fake | Col |") {
		t.Fatalf("MarkdownTablesToKV modified table inside fenced code block: %s", kv)
	}
}

// Ported from RAGFlow internal/parser/chunk/postprocess_test.go
func TestMergeAndFilter_RAGFlowParity(t *testing.T) {
	makeRaw := func(texts ...string) []Chunk {
		out := make([]Chunk, len(texts))
		for i, s := range texts {
			out[i] = Chunk{Index: i, Text: s, Size: utf8.RuneCountInString(s)}
		}
		return out
	}

	// Merge must count runes, not bytes!
	mCJK := Merge(makeRaw("甲乙丙丁", "戊己庚辛", "壬癸子丑"), MergeConfig{TargetSize: 12})
	if got, want := chunkTexts(mCJK), []string{"甲乙丙丁 戊己庚辛", "壬癸子丑"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("Merge CJK runes = %v, want %v", got, want)
	}
	mASCII := Merge(makeRaw("abcd", "efgh", "ijkl"), MergeConfig{TargetSize: 12})
	if got, want := chunkTexts(mASCII), []string{"abcd efgh", "ijkl"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("Merge ASCII = %v, want %v", got, want)
	}
	mOversize := Merge(makeRaw("甲乙丙丁", "戊己庚辛"), MergeConfig{TargetSize: 4})
	if got, want := chunkTexts(mOversize), []string{"甲乙丙丁", "戊己庚辛"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("Merge oversize = %v, want %v", got, want)
	}

	// Filter
	f1 := Filter(makeRaw("a", "bb", "cccc", "ddddd"), FilterConfig{MinSize: 2})
	if got, want := chunkTexts(f1), []string{"bb", "cccc", "ddddd"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("Filter MinSize = %v, want %v", got, want)
	}
	f2 := Filter(makeRaw("x", "  ", "x", "y", ""), FilterConfig{DropEmpty: true, DropDuplicates: true})
	if got, want := chunkTexts(f2), []string{"x", "y"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("Filter DropEmpty+DropDuplicates = %v, want %v", got, want)
	}
	f3 := Filter(makeRaw("a", "a ", "a"), FilterConfig{DropDuplicates: true})
	if got, want := chunkTexts(f3), []string{"a", "a "}; !reflect.DeepEqual(got, want) {
		t.Fatalf("Filter exact dedup = %v, want %v", got, want)
	}
}

func TestCascadeChunkerPipelineAndConcurrency(t *testing.T) {
	doc := `# 产品架构手册

## 1. 检索管线

PostgreSQL 与 SQLite FTS5 在多语言检索场景下需要保持一致的召回和重排逻辑。这段描述故意写得比较长，用来验证级联分块器在章节超长时是否能够自动线性化表格并进一步按段落、句子、长度逐级降级切分，同时保留上级标题面包屑。

| 组件 | 语言 | 依赖 |
| --- | --- | --- |
| tokenize | C++/Go | 零第三方 Go 依赖 |
| chunk | Pure Go | 标准库 + normalize |

## 2. 隐私脱敏

支持邮箱、网址、IPv4 与身份证号校验提取。
`

	pipe := NewCascade(CascadeConfig{
		Size:    120,
		Overlap: 20,
		Preprocess: &PreprocessConfig{
			NormalizeNewlines: true,
			StripWhitespace:   true,
		},
		Filter: &FilterConfig{
			DropEmpty:      true,
			DropDuplicates: true,
		},
	})
	chunks := pipe.Chunk(doc)
	if len(chunks) < 2 {
		t.Fatalf("expected >= 2 cascade chunks, got %d: %+v", len(chunks), chunks)
	}
	hasKV := false
	hasLangZH := false
	for i, c := range chunks {
		if c.Index != i {
			t.Fatalf("non-contiguous index %d at %d", c.Index, i)
		}
		if c.Size > 120 {
			t.Fatalf("cascade chunk %d exceeded size 120: size=%d text=%q", i, c.Size, c.Text)
		}
		if strings.Contains(c.Text, "组件:tokenize;语言:C++/Go") {
			hasKV = true
		}
		if c.Language == normalize.LangZH {
			hasLangZH = true
		}
	}
	if !hasKV {
		t.Fatalf("expected linearized table KV in cascade output: %+v", chunks)
	}
	if !hasLangZH {
		t.Fatalf("expected LangZH detection in chunks: %+v", chunks)
	}

	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 50; i++ {
				_ = pipe.Chunk(doc)
			}
		}()
	}
	wg.Wait()
}
