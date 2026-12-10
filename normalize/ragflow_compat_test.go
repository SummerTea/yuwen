package normalize

import "testing"

// Parity cases ported from upstream RAGFlow internal/service/nlp/query_builder_test.go.

func TestRAGFlowCompat_FullToHalf(t *testing.T) {
	tests := []struct {
		name     string
		input    string
		expected string
	}{
		{"Empty", "", ""},
		{"Half-width remains", "hello world 123", "hello world 123"},
		{"Full-width uppercase", "ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺ", "ABCDEFGHIJKLMNOPQRSTUVWXYZ"},
		{"Full-width lowercase", "ａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ", "abcdefghijklmnopqrstuvwxyz"},
		{"Full-width digits", "０１２３４５６７８９", "0123456789"},
		{"Full-width punctuation", "！＂＃＄％＆＇（）＊＋，－．／：；＜＝＞？＠［＼］＾＿｀｛｜｝～", "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"},
		{"Full-width space", "　", " "},
		{"Mixed full-width and half-width", "Ｈｅｌｌｏ　Ｗｏｒｌｄ！123", "Hello World!123"},
		{"Chinese characters unchanged", "你好世界", "你好世界"},
		{"Japanese characters unchanged", "こんにちは", "こんにちは"},
		{"Korean characters unchanged", "안녕하세요", "안녕하세요"},
		{"Full-width at sign", "＠＠＠", "@@@"},
		{"Control char below range", "\u001F", "\u001F"},
		{"DEL char above range", "\u007F", "\u007F"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := FullToHalf(tt.input); got != tt.expected {
				t.Errorf("FullToHalf(%q) = %q, want %q", tt.input, got, tt.expected)
			}
		})
	}
}

func TestRAGFlowCompat_TradToSimp(t *testing.T) {
	tests := []struct {
		name     string
		input    string
		expected string
	}{
		{"Empty", "", ""},
		{"Simplified unchanged", "简体中文测试", "简体中文测试"},
		{"Traditional conversion", "繁體中文測試", "繁体中文测试"},
		{"Traditional sentence", "我學習中文已經三年了", "我学习中文已经三年了"},
		{"Traditional with numbers", "電話號碼123", "电话号码123"},
		{"Traditional with English", "Hello世界", "Hello世界"},
		{"Traditional punctuation", "請問，你好嗎？", "请问，你好吗？"},
		{"Mixed traditional and simplified", "這是一個简体测试", "这是一个简体测试"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := TradToSimp(tt.input); got != tt.expected {
				t.Errorf("TradToSimp(%q) = %q, want %q", tt.input, got, tt.expected)
			}
		})
	}
}

func TestRAGFlowCompat_AddSpaceBetweenEngZh(t *testing.T) {
	tests := []struct {
		name     string
		input    string
		expected string
	}{
		{"Empty", "", ""},
		{"English only", "hello world", "hello world"},
		{"Chinese only", "你好世界", "你好世界"},
		{"ENG+ZH", "hello世界", "hello 世界"},
		{"ZH+ENG", "世界hello", "世界 hello"},
		{"ENG+NUM+ZH", "abc123测试", "abc123 测试"},
		{"ZH+ENG+NUM", "测试abc123", "测试 abc123"},
		{"Multiple", "hello世界test测试", "hello 世界 test 测试"},
		{"Already spaced", "hello 世界", "hello 世界"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := AddSpaceBetweenEngZh(tt.input); got != tt.expected {
				t.Errorf("AddSpaceBetweenEngZh(%q) = %q, want %q", tt.input, got, tt.expected)
			}
		})
	}
}

func TestRAGFlowCompat_StripQuestionWords(t *testing.T) {
	tests := []struct {
		name     string
		input    string
		expected string
	}{
		{"Empty", "", ""},
		{"No stop words", "普通文本", "普通文本"},
		{"Chinese question word", "请问如何操作", "操作"},
		{"Chinese stop word 怎么办", "怎么办安装", "安装"},
		{"English what", "what is this", "this"},
		{"English who all-stopword fallback", "who are you", "who are you"},
		{"Mixed stop words", "请问what is the problem", "problem"},
		{"All removed reverts", "请问", "请问"},
		{"English articles", "the cat is on a mat", "cat mat"},
		{"Case insensitive", "WHAT IS THIS", "THIS"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := StripQuestionWords(tt.input); got != tt.expected {
				t.Errorf("StripQuestionWords(%q) = %q, want %q", tt.input, got, tt.expected)
			}
		})
	}
}
