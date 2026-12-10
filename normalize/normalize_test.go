package normalize

import "testing"

func TestFullToHalf(t *testing.T) {
	cases := []struct {
		name string
		in   string
		want string
	}{
		{name: "empty", in: "", want: ""},
		{name: "ascii_fast_path", in: "hello 123!", want: "hello 123!"},
		{name: "fullwidth_ascii_and_space", in: "ＡＢＣ　１２３！？", want: "ABC 123!?"},
		{name: "mixed_cjk_preserves_cjk", in: "中文（測試）　ａｂｃ", want: "中文(測試) abc"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := FullToHalf(tc.in); got != tc.want {
				t.Fatalf("FullToHalf(%q) = %q, want %q", tc.in, got, tc.want)
			}
		})
	}
}

func TestTradToSimp(t *testing.T) {
	for k, v := range commonTradToSimp {
		if k == v {
			t.Fatalf("commonTradToSimp has identity entry %q", k)
		}
	}

	cases := []struct {
		in   string
		want string
	}{
		{in: "", want: ""},
		{in: "简体中文123", want: "简体中文123"},
		{in: "繁體中文資訊檢索系統與計算機科學", want: "繁体中文资讯检索系统与计算机科学"},
		{in: "臺灣銀行與開源軟件開發", want: "台湾银行与开源软件开发"},
	}
	for _, tc := range cases {
		if got := TradToSimp(tc.in); got != tc.want {
			t.Errorf("TradToSimp(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}

	custom := map[rune]rune{'舊': '旧'}
	if got := TradToSimpWithMap("舊金山", custom); got != "旧金山" {
		t.Errorf("TradToSimpWithMap got %q, want 旧金山", got)
	}
}

func TestAddSpaceBetweenEngZh(t *testing.T) {
	cases := []struct {
		in   string
		want string
	}{
		{in: "", want: ""},
		{in: "ABC123中文ABC456", want: "ABC123 中文 ABC456"},
		{in: "Go语言RAGFlow引擎", want: "Go 语言 RAGFlow 引擎"},
		{in: "已有 空格 不重复", want: "已有 空格 不重复"},
	}
	for _, tc := range cases {
		if got := AddSpaceBetweenEngZh(tc.in); got != tc.want {
			t.Errorf("AddSpaceBetweenEngZh(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestRemoveRedundantSpaces(t *testing.T) {
	cases := []struct {
		in   string
		want string
	}{
		{in: "", want: ""},
		{in: "hello , world !", want: "hello , world!"},
		{in: "( hello ) !", want: "(hello) !"},
		{in: "( hello world )!", want: "(hello world)!"},
		{in: "中文 。 测试 ！", want: "中文。测试！"},
		{in: "привет мир", want: "привет мир"},
		{in: "के बाद", want: "के बाद"},
	}
	for _, tc := range cases {
		if got := RemoveRedundantSpaces(tc.in); got != tc.want {
			t.Errorf("RemoveRedundantSpaces(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestMarkdownAndWhitespace(t *testing.T) {
	md := "  ```markdown\n# Title\nBody\n```  "
	if got := CleanMarkdownBlock(md); got != "# Title\nBody" {
		t.Fatalf("CleanMarkdownBlock got %q", got)
	}
	plain := "  # Title\n```go\ncode\n```  "
	if got := CleanMarkdownBlock(plain); got != "# Title\n```go\ncode\n```" {
		t.Fatalf("CleanMarkdownBlock untouched got %q", got)
	}

	if got := CleanNewlines("a\r\nb\r\n\r\n\r\nc\rd"); got != "a\nb\n\nc\nd" {
		t.Fatalf("CleanNewlines got %q", got)
	}
	if got := NormalizeWhitespace("  hello\t\tworld  \r\n\r\n\r\n  foo   bar  "); got != "hello world\n\nfoo bar" {
		t.Fatalf("NormalizeWhitespace got %q", got)
	}
}

func TestLanguageDetection(t *testing.T) {
	if !HasChinese("Go语言") || HasChinese("Golang 1.22") {
		t.Fatal("HasChinese mismatch")
	}
	if !IsChinese("机器学习算法") || IsChinese("machine learning 算法") {
		// "machine learning 算法": non-space runes = 17, zh = 2 (2/17 = 0.117 <= 0.2)
		t.Fatal("IsChinese mismatch")
	}
	if !IsEnglish("PostgreSQL full-text search 2025!") || IsEnglish("Go语言") || IsEnglish("123456") {
		t.Fatal("IsEnglish mismatch")
	}

	cases := []struct {
		in   string
		want Lang
	}{
		{in: "", want: LangUnknown},
		{in: "   \t\n", want: LangUnknown},
		{in: "向量数据库检索", want: LangZH},
		{in: "How to configure vector search?", want: LangEN},
		{in: "привет мир", want: LangOther},
	}
	for _, tc := range cases {
		if got := DetectLanguage(tc.in); got != tc.want {
			t.Errorf("DetectLanguage(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestStripQuestionWords(t *testing.T) {
	cases := []struct {
		name string
		in   string
		want string
	}{
		{name: "empty", in: "   ", want: ""},
		{name: "zh_question", in: "请问向量数据库怎么配置呀", want: "向量数据库配置"},
		{name: "zh_shishenme", in: "什么是RAGFlow？", want: "RAGFlow？"},
		{name: "en_adjacent_stopwords", in: "what is the price of a book", want: "price book"},
		{name: "en_mixed_case", in: "How do I configure the index", want: "configure index"},
		{name: "all_stopwords_fallback", in: "how are you", want: "how are you"},
		{name: "zh_all_stopwords_fallback", in: "请问怎么样", want: "请问怎么样"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := StripQuestionWords(tc.in)
			if got != tc.want {
				t.Fatalf("StripQuestionWords(%q) = %q, want %q", tc.in, got, tc.want)
			}
			// Must be idempotent
			if again := StripQuestionWords(got); again != got {
				t.Fatalf("StripQuestionWords not idempotent: %q -> %q", got, again)
			}
		})
	}
}
