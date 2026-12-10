package weight

import (
	"errors"
	"math"
	"reflect"
	"strings"
	"sync"
	"testing"
)

type mockTokenizer struct {
	segments map[string][]string
	fg       map[string][]string
	dict     map[string]struct {
		freq int
		pos  string
	}
}

func (m *mockTokenizer) SegmentStrings(text string) []string {
	if seg, ok := m.segments[text]; ok {
		return seg
	}
	return strings.Fields(text)
}

func (m *mockTokenizer) FineGrained(tokens []string) []string {
	var out []string
	for _, tk := range tokens {
		if fg, ok := m.fg[tk]; ok {
			out = append(out, fg...)
			continue
		}
		out = append(out, strings.Fields(tk)...)
	}
	return out
}

func (m *mockTokenizer) Lookup(term string) (int, string, bool) {
	if e, ok := m.dict[term]; ok {
		return e.freq, e.pos, true
	}
	return 0, "", false
}

type mockLangTokenizer struct {
	*mockTokenizer
}

func (m *mockLangTokenizer) SegmentStringsWithLanguage(text, language string) []string {
	return m.SegmentStrings(language + ":" + text)
}

func (m *mockLangTokenizer) FineGrainedWithLanguage(tokens []string, language string) []string {
	return m.FineGrained(tokens)
}

func newTestMockTokenizer() *mockTokenizer {
	return &mockTokenizer{
		segments: map[string][]string{
			"请问 向量 数据库 5 和 go 1":          {"请问", "向量", "数据库", "5", "和", "go", "1", ",bad"},
			"多 工位 设备":                      {"多", "工位", "设备"},
			"a b c d":                      {"a", "b", "c", "d"},
			"a b c d e f":                  {"a", "b", "c", "d", "e", "f"},
			"请问多工位设备如何运行？":                 {"请问", "多", "工位", "设备", "如何", "运行", "？"},
			"张伟访问北京科技大学":                   {"张伟", "访问", "北京科技大学"},
			"microsoft corp vs func token": {"microsoft", "corp", "vs", "func", "token"},
		},
		fg: map[string][]string{
			"北京科技大学":   {"北京", "科技", "大学"},
			"无限递归测试词条": {"无限递归测试词条", "无限递归测试词条"}, // intentionally longer/equal to test cycle guard
		},
		dict: map[string]struct {
			freq int
			pos  string
		}{
			"向量":   {freq: 5000, pos: "n"},
			"数据库":  {freq: 2000, pos: "n"},
			"张伟":   {freq: 0, pos: ""},
			"访问":   {freq: 80000, pos: "v"},
			"北京":   {freq: 200000, pos: "ns"},
			"科技":   {freq: 90000, pos: "n"},
			"大学":   {freq: 150000, pos: "n"},
			"然而":   {freq: 100000, pos: "c"},
			"我们":   {freq: 500000, pos: "r"},
			"已经":   {freq: 300000, pos: "d"},
			"a b":  {freq: 100, pos: "n"},
			"test": {freq: 500, pos: "n"},
		},
	}
}

func TestNewCalculatorValidationAndDefaults(t *testing.T) {
	if _, err := NewCalculator(Config{}); !errors.Is(err, ErrNilTokenizer) {
		t.Fatalf("expected ErrNilTokenizer, got %v", err)
	}

	calc, err := NewCalculator(Config{Tokenizer: newTestMockTokenizer()})
	if err != nil {
		t.Fatalf("NewCalculator failed: %v", err)
	}
	if label := calc.NER("阿为特"); label != "stock" {
		t.Fatalf("expected embedded ner.json stock label for 阿为特, got %q", label)
	}
	if !calc.IsStopWord("请问") {
		t.Fatal("expected 请问 to be a default stopword")
	}

	bare, err := NewCalculator(Config{
		Tokenizer:          newTestMockTokenizer(),
		DisableDefaultNER:  true,
		DisableDefaultStop: true,
	})
	if err != nil {
		t.Fatalf("bare NewCalculator failed: %v", err)
	}
	if bare.NER("阿为特") != "" {
		t.Fatal("DisableDefaultNER should leave NER empty")
	}
	if bare.IsStopWord("请问") {
		t.Fatal("DisableDefaultStop should leave stopwords empty")
	}
}

func TestPretokenTokenMergeAndSplit(t *testing.T) {
	calc, err := NewCalculator(Config{
		Tokenizer: newTestMockTokenizer(),
		NER: map[string]string{
			"vs":   "func",
			"func": "func",
		},
	})
	if err != nil {
		t.Fatalf("NewCalculator failed: %v", err)
	}

	gotNoDigit := calc.Pretoken("请问 向量 数据库 5 和 go 1", false, true)
	wantNoDigit := []string{"向量", "数据库", "和", "go"}
	if !reflect.DeepEqual(gotNoDigit, wantNoDigit) {
		t.Fatalf("Pretoken(!num) = %v, want %v", gotNoDigit, wantNoDigit)
	}

	gotWithDigit := calc.Pretoken("请问 向量 数据库 5 和 go 1", true, false)
	wantWithDigit := []string{"请问", "向量", "数据库", "5", "和", "go", "1"}
	if !reflect.DeepEqual(gotWithDigit, wantWithDigit) {
		t.Fatalf("Pretoken(num, !stop) = %v, want %v", gotWithDigit, wantWithDigit)
	}

	// TokenMerge cases
	if got := calc.TokenMerge([]string{"多", "工位", "设备"}); !reflect.DeepEqual(got, []string{"多 工位", "设备"}) {
		t.Fatalf("TokenMerge leading char+word = %v", got)
	}
	if got := calc.TokenMerge([]string{"a", "b", "c", "d"}); !reflect.DeepEqual(got, []string{"a b c d"}) {
		t.Fatalf("TokenMerge 4 short tokens = %v", got)
	}
	if got := calc.TokenMerge([]string{"a", "b", "c", "d", "e", "f"}); !reflect.DeepEqual(got, []string{"a b", "c d", "e f"}) {
		t.Fatalf("TokenMerge 6 short tokens = %v", got)
	}

	// Split cases
	if got := calc.Split("   \t "); got != nil {
		t.Fatalf("Split empty = %v, want nil", got)
	}
	if got := calc.Split("OpenAI GPT 搜索 引擎"); !reflect.DeepEqual(got, []string{"OpenAI GPT", "搜索", "引擎"}) {
		t.Fatalf("Split adjacent English = %v", got)
	}
	if got := calc.Split("microsoft vs apple"); !reflect.DeepEqual(got, []string{"microsoft", "vs", "apple"}) {
		t.Fatalf("Split func barrier = %v", got)
	}
}

func TestSurnameAndWeights(t *testing.T) {
	if !IsChineseSurname("张伟") || !IsChineseSurname("欧阳修") || !IsChineseSurname("司马迁") {
		t.Fatal("expected valid Chinese names to match IsChineseSurname")
	}
	if IsChineseSurname("成功") || IsChineseSurname("张的") || IsChineseSurname("万元") || IsChineseSurname("张三万元") || IsChineseSurname("王") || IsChineseSurname("ab") {
		t.Fatal("expected invalid/blacklisted/suffixed words to be rejected by IsChineseSurname")
	}

	tok := newTestMockTokenizer()
	calcWithSurname, err := NewCalculator(Config{
		Tokenizer:     tok,
		EnableSurname: true,
		NER: map[string]string{
			"北京科技大学": "sch",
		},
	})
	if err != nil {
		t.Fatalf("NewCalculator failed: %v", err)
	}

	wts := calcWithSurname.Weights([]string{"我们", "访问", "张伟", "北京科技大学", "无限递归测试词条"}, false)
	if len(wts) != 5 {
		t.Fatalf("expected 5 weights, got %d", len(wts))
	}
	sum := 0.0
	weightByTerm := make(map[string]float64, len(wts))
	for _, tw := range wts {
		if math.IsNaN(tw.Weight) || math.IsInf(tw.Weight, 0) || tw.Weight <= 0 {
			t.Fatalf("invalid weight for %q: %v", tw.Text, tw.Weight)
		}
		sum += tw.Weight
		weightByTerm[tw.Text] = tw.Weight
	}
	if math.Abs(sum-1.0) > 1e-9 {
		t.Fatalf("L1 sum = %v, want 1.0", sum)
	}
	if weightByTerm["张伟"] <= weightByTerm["访问"] {
		t.Fatalf("expected surname 张伟 (%v) > frequent verb 访问 (%v)", weightByTerm["张伟"], weightByTerm["访问"])
	}
	if weightByTerm["我们"] >= weightByTerm["北京科技大学"] {
		t.Fatalf("expected pronoun 我们 (%v) < sch entity 北京科技大学 (%v)", weightByTerm["我们"], weightByTerm["北京科技大学"])
	}

	// Verify EnableSurname=false gives 张伟 normal tag weight (smaller than EnableSurname=true relative to 访问)
	calcNoSurname, err := NewCalculator(Config{Tokenizer: tok, EnableSurname: false})
	if err != nil {
		t.Fatalf("NewCalculator failed: %v", err)
	}
	wtsNo := calcNoSurname.Weights([]string{"张伟", "访问"}, false)
	wtsYes := calcWithSurname.Weights([]string{"张伟", "访问"}, false)
	ratioNo := wtsNo[0].Weight / wtsNo[1].Weight
	ratioYes := wtsYes[0].Weight / wtsYes[1].Weight
	if ratioYes <= ratioNo*2.5 {
		t.Fatalf("expected EnableSurname ratio (%v) >> non-surname ratio (%v)", ratioYes, ratioNo)
	}

	// Verify alphabeticOOVFrequency scaling
	shortFreq, ok1 := alphabeticOOVFrequency("go")
	longFreq, ok2 := alphabeticOOVFrequency("postgresql")
	if !ok1 || !ok2 || shortFreq != 300 || longFreq >= shortFreq || longFreq < 10 {
		t.Fatalf("alphabeticOOVFrequency unexpected: short=%v(%v) long=%v(%v)", shortFreq, ok1, longFreq, ok2)
	}
	if _, ok := alphabeticOOVFrequency("中文"); ok {
		t.Fatal("expected Chinese text not to match alphabeticOOVFrequency")
	}
}

func TestKeywordsAndOverlayConcurrency(t *testing.T) {
	baseTok := newTestMockTokenizer()
	baseTok.segments["向量 数据库 优化 向量"] = []string{"向量", "数据库", "优化", "向量"}
	calc, err := NewCalculator(Config{
		Tokenizer:          baseTok,
		DisableDefaultNER:  true,
		DisableDefaultStop: true,
	})
	if err != nil {
		t.Fatalf("NewCalculator failed: %v", err)
	}

	kws := calc.Keywords("向量 数据库 优化 向量", 2)
	if len(kws) != 2 {
		t.Fatalf("Keywords top 2 got %d items: %+v", len(kws), kws)
	}

	// LanguageTokenizer path
	lt := &mockLangTokenizer{mockTokenizer: newTestMockTokenizer()}
	lt.segments["German:test"] = []string{"test"}
	calcLang, err := NewCalculator(Config{Tokenizer: lt, DisableDefaultNER: true, DisableDefaultStop: true})
	if err != nil {
		t.Fatalf("NewCalculator lang failed: %v", err)
	}
	if got := calcLang.PretokenWithLanguage("test", true, true, "German"); !reflect.DeepEqual(got, []string{"test"}) {
		t.Fatalf("PretokenWithLanguage got %v", got)
	}

	// Immutability + Overlay + Race test
	ov := calc.WithOverlay(CalculatorOverlay{
		AddNER:       map[string]string{"优化": "corp"},
		AddStopWords: []string{"了"},
		AddDocFreq:   map[string]int{"优化": 100000},
	})
	if calc.NER("优化") != "" {
		t.Fatal("WithOverlay mutated receiver NER")
	}
	if ov.NER("优化") != "corp" {
		t.Fatalf("WithOverlay missing NER, got %q", ov.NER("优化"))
	}
	ov2 := ov.WithOverlay(CalculatorOverlay{RemoveNER: []string{"优化"}})
	if ov2.NER("优化") != "" || ov.NER("优化") != "corp" {
		t.Fatal("second overlay failed isolation")
	}

	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 100; i++ {
				_ = ov.Weights([]string{"向量", "数据库", "优化"}, false)
				_ = ov.Keywords("向量 数据库 优化 向量", 3)
			}
		}()
	}
	wg.Wait()
}
