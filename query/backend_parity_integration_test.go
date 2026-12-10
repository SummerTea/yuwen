//go:build integration

package query_test

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"sort"
	"strconv"
	"strings"
	"testing"

	"github.com/SummerTea/yuwen/normalize"
	"github.com/SummerTea/yuwen/query"
	"github.com/SummerTea/yuwen/query/es"
	"github.com/SummerTea/yuwen/query/fts5"
	"github.com/SummerTea/yuwen/query/pg"
	"github.com/SummerTea/yuwen/score"
	"github.com/SummerTea/yuwen/tokenize"
	"github.com/SummerTea/yuwen/weight"
)

type testStack struct {
	seg     *tokenize.Segmenter
	calc    *weight.Calculator
	syn     *weight.Synonym
	planner *query.Planner
}

func initTestStack(t *testing.T) *testStack {
	t.Helper()
	dictPath := os.Getenv("YUWEN_TEST_HUQIE_TXT")
	if dictPath == "" {
		t.Skip("set YUWEN_TEST_HUQIE_TXT to run live engine parity integration tests")
	}

	seg, err := tokenize.New(tokenize.Config{
		DictPath:  dictPath,
		CachePath: filepath.Join(t.TempDir(), "huqie.trie"),
	})
	if err != nil {
		t.Fatalf("tokenize.New failed: %v", err)
	}
	t.Cleanup(func() { _ = seg.Close() })

	calc, err := weight.NewCalculator(weight.Config{
		Tokenizer:     seg,
		EnableSurname: true,
	})
	if err != nil {
		t.Fatalf("weight.NewCalculator failed: %v", err)
	}

	syn, err := weight.NewSynonym(weight.SynonymConfig{
		Entries: map[string][]string{
			"电脑": {"计算机"},
		},
	})
	if err != nil {
		t.Fatalf("weight.NewSynonym failed: %v", err)
	}

	planner, err := query.NewPlanner(query.PlannerConfig{
		Tokenizer:  seg,
		Calculator: calc,
		Synonym:    syn,
	})
	if err != nil {
		t.Fatalf("query.NewPlanner failed: %v", err)
	}

	return &testStack{seg: seg, calc: calc, syn: syn, planner: planner}
}

func (s *testStack) contentCut(text string) string {
	norm := normalize.AddSpaceBetweenEngZh(normalize.TradToSimp(normalize.FullToHalf(strings.ToLower(text))))
	return strings.Join(s.seg.SegmentStrings(norm), " ")
}

func (s *testStack) contentSmCut(text string) string {
	norm := normalize.AddSpaceBetweenEngZh(normalize.TradToSimp(normalize.FullToHalf(strings.ToLower(text))))
	tks := s.seg.SegmentStrings(norm)
	return strings.Join(s.seg.FineGrained(tks), " ")
}

type pgRunner struct {
	bin  string
	host string
	port string
	user string
	pass string
	db   string
}

func newPGRunner(t *testing.T) *pgRunner {
	t.Helper()
	candidates := []string{
		os.Getenv("YUWEN_TEST_PSQL"),
		"/opt/homebrew/Cellar/postgresql@18/18.4/bin/psql",
		"/opt/homebrew/opt/postgresql@18/bin/psql",
		"/opt/homebrew/bin/psql",
	}
	if p, err := exec.LookPath("psql"); err == nil {
		candidates = append([]string{p}, candidates...)
	}

	var bin string
	for _, c := range candidates {
		if c == "" {
			continue
		}
		if fi, err := os.Stat(c); err == nil && !fi.IsDir() {
			bin = c
			break
		}
	}
	if bin == "" {
		t.Skip("psql binary not found; set YUWEN_TEST_PSQL to run live PG parity tests")
	}

	r := &pgRunner{
		bin:  bin,
		host: envOr("YUWEN_TEST_PG_HOST", "127.0.0.1"),
		port: envOr("YUWEN_TEST_PG_PORT", "5432"),
		user: envOr("YUWEN_TEST_PG_USER", "postgres"),
		pass: envOr("YUWEN_TEST_PG_PASS", "123456"),
		db:   envOr("YUWEN_TEST_PG_DB", "postgres"),
	}
	ver, err := r.exec("SELECT version();")
	if err != nil {
		t.Fatalf("failed to connect to PostgreSQL (%s:%s db=%s user=%s): %v", r.host, r.port, r.db, r.user, err)
	}
	t.Logf("connected to live PostgreSQL: %s", strings.TrimSpace(ver))
	return r
}

func (p *pgRunner) exec(sqlScript string) (string, error) {
	cmd := exec.Command(
		p.bin,
		"-h", p.host,
		"-p", p.port,
		"-U", p.user,
		"-d", p.db,
		"-v", "ON_ERROR_STOP=1",
		"-X", "-q", "-A", "-t",
		"-F", "|",
	)
	cmd.Env = append(os.Environ(), "PGPASSWORD="+p.pass)
	cmd.Stdin = strings.NewReader("SET standard_conforming_strings = on;\nSET client_min_messages = warning;\n" + sqlScript)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return stdout.String(), fmt.Errorf("%w: %s", err, strings.TrimSpace(stderr.String()))
	}
	if strings.TrimSpace(stderr.String()) != "" {
		return stdout.String(), fmt.Errorf("unexpected PostgreSQL stderr/notice: %s", strings.TrimSpace(stderr.String()))
	}
	return stdout.String(), nil
}

type sqliteRunner struct {
	bin string
}

func newSQLiteRunner(t *testing.T) *sqliteRunner {
	t.Helper()
	bin, err := exec.LookPath("sqlite3")
	if err != nil {
		if fi, statErr := os.Stat("/usr/bin/sqlite3"); statErr == nil && !fi.IsDir() {
			bin = "/usr/bin/sqlite3"
		} else {
			t.Skip("sqlite3 binary not found")
		}
	}
	r := &sqliteRunner{bin: bin}
	out, err := r.exec("SELECT sqlite_version();")
	if err != nil {
		t.Fatalf("sqlite3 check failed: %v", err)
	}
	t.Logf("connected to live SQLite3: %s", strings.TrimSpace(out))
	return r
}

func (s *sqliteRunner) exec(sqlScript string) (string, error) {
	cmd := exec.Command(s.bin, "-separator", "|", ":memory:")
	cmd.Stdin = strings.NewReader(sqlScript)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return stdout.String(), fmt.Errorf("%w: %s", err, strings.TrimSpace(stderr.String()))
	}
	if strings.TrimSpace(stderr.String()) != "" {
		return stdout.String(), fmt.Errorf("unexpected sqlite3 stderr: %s", strings.TrimSpace(stderr.String()))
	}
	return stdout.String(), nil
}

func envOr(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}

func sqlQuote(s string) string {
	return "'" + strings.ReplaceAll(s, "'", "''") + "'"
}

func hasNonASCII(s string) bool {
	for _, r := range s {
		if r > 127 {
			return true
		}
	}
	return false
}

// TestRAGFlowFoldingAndESComparison mirrors upstream
// internal/service/nlp/query_builder_language_test.go and compares ES Lucene
// query_string structures across Chinese, English, and mixed queries.
func TestRAGFlowFoldingAndESComparison(t *testing.T) {
	st := initTestStack(t)

	const slovakInput = "daňové priznanie pre živnostníkov"
	slovakPlan := st.planner.Build(slovakInput, query.WithStemmerLanguage("Slovak"))
	if slovakPlan.OriginalQuery != slovakInput {
		t.Fatalf("OriginalQuery altered: %q", slovakPlan.OriginalQuery)
	}

	esQ := es.Translate(slovakPlan, es.Config{})
	pgQ := pg.Translate(slovakPlan, pg.Config{})
	ftsQ := fts5.Translate(slovakPlan, fts5.Config{})

	if hasNonASCII(esQ.QueryString) || hasNonASCII(pgQ.TSQuery) || hasNonASCII(ftsQ.MatchExpr) {
		t.Fatalf("Slovak folding leaked non-ASCII diacritics: es=%q pg=%q fts=%q", esQ.QueryString, pgQ.TSQuery, ftsQ.MatchExpr)
	}
	for _, kw := range slovakPlan.Keywords {
		if hasNonASCII(kw) {
			t.Fatalf("Slovak keyword leaked diacritics: %q", kw)
		}
	}
	if !strings.Contains(esQ.QueryString, "danove") ||
		!strings.Contains(pgQ.TSQuery, "danove") ||
		!strings.Contains(ftsQ.MatchExpr, "danove") {
		t.Fatalf("folded token 'danove' missing across dialects: es=%q pg=%q fts=%q", esQ.QueryString, pgQ.TSQuery, ftsQ.MatchExpr)
	}

	// Non-folding default English keeps diacritics intact.
	enPlan := st.planner.Build(slovakInput, query.WithStemmerLanguage("English"))
	esEn := es.Translate(enPlan, es.Config{})
	if !hasNonASCII(esEn.QueryString) {
		t.Fatalf("English mode unexpectedly folded Slovak diacritics: %q", esEn.QueryString)
	}

	// Compare translated ES/PG/FTS5 outputs on representative RAGFlow queries.
	fields := []query.FieldBoost{
		{Name: "title_tks", Boost: 10},
		{Name: "title_sm_tks", Boost: 5},
		{Name: "important_kwd", Boost: 30},
		{Name: "important_tks", Boost: 20},
		{Name: "question_tks", Boost: 20},
		{Name: "content_ltks", Boost: 2},
		{Name: "content_sm_ltks", Boost: 1},
	}
	for _, qText := range []string{
		"请问如何安装软件",
		"How to install PostgreSQL software?",
		"Go语言电脑性能优化",
	} {
		p := st.planner.Build(qText)
		e := es.Translate(p, es.Config{Fields: fields})
		g := pg.Translate(p, pg.Config{Fields: fields})
		f := fts5.Translate(p, fts5.Config{
			Columns: []string{"important_kwd", "question_tks", "title_tks", "content_ltks", "content_sm_ltks"},
			Fields:  fields,
		})
		if e.QueryString == "" || g.TSQuery == "" || f.MatchExpr == "" {
			t.Fatalf("empty translation for %q: es=%+v pg=%+v fts=%+v", qText, e, g, f)
		}
		if len(e.Fields) != len(fields) {
			t.Fatalf("ES formatted fields len = %d, want %d", len(e.Fields), len(fields))
		}
		t.Logf("QUERY=%q | ES=%s | PG=%s | FTS5=%s", qText, e.QueryString, g.TSQuery, f.MatchExpr)
	}
}

// TestLivePGAndFTS5AdversarialParse verifies every emitted PG tsquery and SQLite
// FTS5 MATCH expression parses cleanly with zero errors or notices.
func TestLivePGAndFTS5AdversarialParse(t *testing.T) {
	st := initTestStack(t)
	pgRun := newPGRunner(t)
	sqRun := newSQLiteRunner(t)

	inputs := []string{
		"什么是人工智能",
		"刑法第四十四条",
		"how to learn python programming",
		"c++",
		"o'reilly",
		`a\b`,
		"机器学习😊",
		"AND OR NOT NEAR",
		"foo:bar [1 TO 5]",
		"___",
		"？？？！！！",
		strings.TrimSpace(strings.Repeat("w ", 300)),
	}

	var pgSQL strings.Builder
	var ftsSQL strings.Builder
	ftsSQL.WriteString("CREATE VIRTUAL TABLE parse_docs USING fts5(content, tokenize='unicode61');\n")
	ftsSQL.WriteString("INSERT INTO parse_docs VALUES ('seed row');\n")

	expectedChecks := 0
	for i, text := range inputs {
		plan := st.planner.Build(text)
		pgSimple := pg.Simple(plan)
		pgEnh := pg.Translate(plan, pg.Config{})
		ftsSimple := fts5.Simple(plan, fts5.Config{})
		ftsEnh := fts5.Translate(plan, fts5.Config{})

		var pgExprs []string
		if pgSimple != "" {
			pgExprs = append(pgExprs, pgSimple)
		}
		if pgEnh.TSQuery != "" {
			pgExprs = append(pgExprs, pgEnh.TSQuery)
		}
		pgExprs = append(pgExprs, pgEnh.Groups...)

		for j, expr := range pgExprs {
			expectedChecks++
			pgSQL.WriteString(fmt.Sprintf(
				"SELECT CASE WHEN to_tsquery('simple', %s) IS NOT NULL THEN 'OK_%d_%d' ELSE 'NULL_%d_%d' END;\n",
				sqlQuote(expr), i, j, i, j,
			))
		}

		var ftsExprs []string
		if ftsSimple != "" {
			ftsExprs = append(ftsExprs, ftsSimple)
		}
		if ftsEnh.MatchExpr != "" {
			ftsExprs = append(ftsExprs, ftsEnh.MatchExpr)
		}
		ftsExprs = append(ftsExprs, ftsEnh.Groups...)

		for j, expr := range ftsExprs {
			ftsSQL.WriteString(fmt.Sprintf(
				"SELECT 'OK_%d_%d', count(*) FROM parse_docs WHERE parse_docs MATCH %s;\n",
				i, j, sqlQuote(expr),
			))
		}
	}

	pgOut, err := pgRun.exec(pgSQL.String())
	if err != nil {
		t.Fatalf("PostgreSQL adversarial parse failed: %v", err)
	}
	if strings.Contains(pgOut, "NULL_") || strings.Count(pgOut, "OK_") != expectedChecks {
		t.Fatalf("PostgreSQL parse check mismatch (expected %d OK lines):\n%s", expectedChecks, pgOut)
	}

	if _, err := sqRun.exec(ftsSQL.String()); err != nil {
		t.Fatalf("SQLite FTS5 adversarial parse failed: %v", err)
	}
	t.Logf("verified %d PG tsquery parses and FTS5 MATCH parses with zero errors/notices", expectedChecks)
}

// TestLivePGAndFTS5ProximityAndMinMatchSemantics mirrors
// synapse-agent/backend/tests/core/rag/nlp/test_pg_query_integration.py
// on both live PostgreSQL 18.4 and live SQLite3 FTS5.
func TestLivePGAndFTS5ProximityAndMinMatchSemantics(t *testing.T) {
	st := initTestStack(t)
	pgRun := newPGRunner(t)
	sqRun := newSQLiteRunner(t)

	// 1. ZH proximity slop=2: adjacent & distance<=2 hit, distance=4 misses.
	zhProxPG := pg.ProximityExpr([]string{"机器", "学习"}, 2, 4)
	zhProxFTS := fts5.ProximityExpr([]string{"机器", "学习"}, 2)
	docAdj := "机器 学习"
	docWithin2 := "机器 好的 学习"
	docFar := "机器 今天 天气 不错 非常 学习"

	pgRes, err := pgRun.exec(fmt.Sprintf(`
SELECT (to_tsvector('simple', %s) @@ to_tsquery('simple', %s))::text || '|' ||
       (to_tsvector('simple', %s) @@ to_tsquery('simple', %s))::text || '|' ||
       (to_tsvector('simple', %s) @@ to_tsquery('simple', %s))::text;
`, sqlQuote(docAdj), sqlQuote(zhProxPG), sqlQuote(docWithin2), sqlQuote(zhProxPG), sqlQuote(docFar), sqlQuote(zhProxPG)))
	if err != nil {
		t.Fatalf("PG ZH proximity failed: %v", err)
	}
	if strings.TrimSpace(pgRes) != "true|true|false" {
		t.Fatalf("PG ZH proximity = %q, want true|true|false", pgRes)
	}

	ftsRes, err := sqRun.exec(fmt.Sprintf(`
CREATE VIRTUAL TABLE p USING fts5(id UNINDEXED, body, tokenize='unicode61');
INSERT INTO p VALUES ('adj', %s), ('within2', %s), ('far', %s);
SELECT group_concat(id, ',') FROM (SELECT id FROM p WHERE p MATCH %s ORDER BY rowid);
`, sqlQuote(docAdj), sqlQuote(docWithin2), sqlQuote(docFar), sqlQuote(zhProxFTS)))
	if err != nil {
		t.Fatalf("FTS5 ZH proximity failed: %v", err)
	}
	if strings.TrimSpace(ftsRes) != "adj,within2" {
		t.Fatalf("FTS5 ZH proximity hits = %q, want adj,within2", ftsRes)
	}

	// 2. EN strict bigram ordering (`<->` on PG, `+` on FTS5).
	enPlan := st.planner.Build("how to learn python programming")
	if len(enPlan.Clauses) == 0 || len(enPlan.Clauses[0].Proximities) == 0 {
		t.Fatalf("expected EN bigrams in plan: %+v", enPlan)
	}
	firstBigram := enPlan.Clauses[0].Proximities[0].Tokens
	biPG := pg.ProximityExpr(firstBigram, 0, 4)
	biFTS := fts5.ProximityExpr(firstBigram, 0)
	biAdj := strings.Join(firstBigram, " ")
	biRev := firstBigram[1] + " " + firstBigram[0]
	biSep := firstBigram[0] + " something " + firstBigram[1]

	pgBiRes, err := pgRun.exec(fmt.Sprintf(`
SELECT (to_tsvector('simple', %s) @@ to_tsquery('simple', %s))::text || '|' ||
       (to_tsvector('simple', %s) @@ to_tsquery('simple', %s))::text || '|' ||
       (to_tsvector('simple', %s) @@ to_tsquery('simple', %s))::text;
`, sqlQuote(biAdj), sqlQuote(biPG), sqlQuote(biRev), sqlQuote(biPG), sqlQuote(biSep), sqlQuote(biPG)))
	if err != nil {
		t.Fatalf("PG EN bigram failed: %v", err)
	}
	if strings.TrimSpace(pgBiRes) != "true|false|false" {
		t.Fatalf("PG EN bigram = %q, want true|false|false", pgBiRes)
	}

	ftsBiRes, err := sqRun.exec(fmt.Sprintf(`
CREATE VIRTUAL TABLE bi USING fts5(id UNINDEXED, body, tokenize='unicode61');
INSERT INTO bi VALUES ('adj', %s), ('rev', %s), ('sep', %s);
SELECT count(*) || '|' || coalesce((SELECT id FROM bi WHERE bi MATCH %s LIMIT 1), '') FROM bi WHERE bi MATCH %s;
`, sqlQuote(biAdj), sqlQuote(biRev), sqlQuote(biSep), sqlQuote(biFTS), sqlQuote(biFTS)))
	if err != nil {
		t.Fatalf("FTS5 EN bigram failed: %v", err)
	}
	if strings.TrimSpace(ftsBiRes) != "1|adj" {
		t.Fatalf("FTS5 EN bigram = %q, want 1|adj", ftsBiRes)
	}

	// 3. MinMatch group filtering at n=2 (minHits=1) and n>=4 (minHits>=2).
	p2 := st.planner.Build("新能源汽车 机器学习", query.WithMinMatch(0.6))
	pg2 := pg.Translate(p2, pg.Config{})
	fts2 := fts5.Translate(p2, fts5.Config{})
	if len(pg2.Groups) < 2 || pg2.MinHits != 1 || fts2.MinHits != 1 {
		t.Fatalf("unexpected 2-clause MinHits: pg=%+v fts=%+v", pg2, fts2)
	}

	p4 := st.planner.Build("机器学习 自然语言处理 深度学习 神经网络", query.WithMinMatch(0.6))
	pg4 := pg.Translate(p4, pg.Config{})
	fts4 := fts5.Translate(p4, fts5.Config{})
	if len(pg4.Groups) < 4 || pg4.MinHits < 2 || pg4.MinHits != fts4.MinHits {
		t.Fatalf("unexpected 4-clause MinHits: pg=%+v fts=%+v", pg4, fts4)
	}

	docOne := st.contentCut("机器学习")
	docTwo := st.contentCut("机器学习 深度学习")

	pgMinRes, err := pgRun.exec(buildPGGroupHitsSQL(pg4.Groups, pg4.MinHits, []corpusDoc{
		{id: "two", contentLtks: docTwo},
		{id: "one", contentLtks: docOne},
	}))
	if err != nil {
		t.Fatalf("PG MinMatch query failed: %v", err)
	}
	if strings.TrimSpace(pgMinRes) != "two" {
		t.Fatalf("PG MinMatch(n=%d, hits>=%d) = %q, want two", len(pg4.Groups), pg4.MinHits, pgMinRes)
	}

	ftsMinRes, err := sqRun.exec(buildFTS5GroupHitsSQL(fts4.Groups, fts4.MinHits, []corpusDoc{
		{id: "two", contentLtks: docTwo},
		{id: "one", contentLtks: docOne},
	}))
	if err != nil {
		t.Fatalf("FTS5 MinMatch query failed: %v", err)
	}
	if strings.TrimSpace(ftsMinRes) != "two" {
		t.Fatalf("FTS5 MinMatch(n=%d, hits>=%d) = %q, want two", len(fts4.Groups), fts4.MinHits, ftsMinRes)
	}
}

type corpusDoc struct {
	id            string
	title         string
	content       string
	importantKwd  string
	questionTks   string
	titleTks      string
	contentLtks   string
	contentSmLtks string
}

func buildPGGroupHitsSQL(groups []string, minHits int, docs []corpusDoc) string {
	var b strings.Builder
	b.WriteString("CREATE TEMP TABLE gm (id text, tsv tsvector);\n")
	for _, d := range docs {
		b.WriteString(fmt.Sprintf("INSERT INTO gm VALUES (%s, to_tsvector('simple', %s));\n", sqlQuote(d.id), sqlQuote(d.contentLtks)))
	}
	var sumExprs []string
	for _, g := range groups {
		sumExprs = append(sumExprs, fmt.Sprintf("(tsv @@ to_tsquery('simple', %s))::int", sqlQuote(g)))
	}
	b.WriteString(fmt.Sprintf("SELECT coalesce(string_agg(id, ',' ORDER BY id), '') FROM gm WHERE (%s) >= %d;\n", strings.Join(sumExprs, " + "), minHits))
	return b.String()
}

func buildFTS5GroupHitsSQL(groups []string, minHits int, docs []corpusDoc) string {
	var b strings.Builder
	b.WriteString("CREATE VIRTUAL TABLE gm USING fts5(id UNINDEXED, content_ltks, tokenize='unicode61');\n")
	for _, d := range docs {
		b.WriteString(fmt.Sprintf("INSERT INTO gm VALUES (%s, %s);\n", sqlQuote(d.id), sqlQuote(d.contentLtks)))
	}
	b.WriteString("WITH hits(id) AS (\n")
	for i, g := range groups {
		if i > 0 {
			b.WriteString("  UNION ALL\n")
		}
		b.WriteString(fmt.Sprintf("  SELECT id FROM gm WHERE gm MATCH %s\n", sqlQuote(g)))
	}
	b.WriteString(fmt.Sprintf("), passed AS (SELECT id FROM hits GROUP BY id HAVING count(*) >= %d ORDER BY id)\n", minHits))
	b.WriteString("SELECT coalesce(group_concat(id, ','), '') FROM passed;\n")
	return b.String()
}

// TestLivePGvsFTS5CorpusParityAndRerank indexes a 23-document bilingual corpus
// into both live PostgreSQL 18.4 and live SQLite3 FTS5 and verifies retrieval
// parity, field-weight ordering, and post-retrieval TokenScorer reranking.
func TestLivePGvsFTS5CorpusParityAndRerank(t *testing.T) {
	st := initTestStack(t)
	pgRun := newPGRunner(t)
	sqRun := newSQLiteRunner(t)

	rawDocs := []corpusDoc{
		{id: "zh-ai", title: "AI 技术", content: "人工智能是计算机科学的重要分支，研究如何让机器模拟人类智能", importantKwd: "人工智能", questionTks: "人工智能"},
		{id: "zh-ai-ml", content: "机器学习与深度学习是人工智能的核心技术，自然语言处理应用广泛"},
		{id: "zh-ml-only", content: "机器学习模型训练需要大量标注数据"},
		{id: "zh-nlp-only", content: "自然语言处理在智能客服系统中应用广泛"},
		{id: "zh-cook", content: "红烧肉是经典中式菜肴，用带皮五花肉慢炖而成"},
		{id: "zh-weather", content: "今天天气很好，适合户外运动"},
		{id: "zh-cook-weather", content: "天气寒冷时适合吃红烧肉暖身"},
		{id: "zh-fin", content: "量化金融交易策略涉及投资组合优化与风险管理"},
		{id: "zh-en-mix", content: "AI技术在金融风控场景的落地实践"},
		{id: "zh-fw", content: "ＡＩ在制造业广泛应用，提升生产效率"},
		{id: "zh-trad", content: "网络安全是重要议题，涉及数据隐私保护"},
		{id: "zh-how", content: "这个流程怎么做才合规，需要仔细评估"},
		{id: "zh-title-only", title: "量子计算", content: "这是一段普通的示例正文，与主题无关"},
		{id: "zh-kwd-only", content: "普通正文示例", importantKwd: "区块链"},
		{id: "zh-q-tks-only", content: "普通正文示例", questionTks: "智能合约"},
		{id: "zh-computer", content: "计算机是重要的科研工具"},
		{id: "en-py", content: "python is a programming language for machine learning and data science"},
		{id: "en-ml", content: "machine learning models need large amounts of training data"},
		{id: "en-data", content: "data engineering pipelines process structured and unstructured data"},
		{id: "en-openai", content: "openai releases new api features for developers"},
		{id: "en-phrase", content: "neural network architectures improve model accuracy"},
		{id: "en-prox", content: "large language models are trained on text corpora"},
		{id: "en-title-only", title: "postgresql", content: "some unrelated generic text here"},
		{id: "en-oreilly", content: "reading o'reilly technical books helps engineers grow"},
		{id: "en-cpp", content: "c++ is used for system programming"},
	}

	docs := make([]corpusDoc, len(rawDocs))
	docByID := make(map[string]corpusDoc, len(rawDocs))
	for i, d := range rawDocs {
		d.importantKwd = st.contentCut(d.importantKwd)
		d.questionTks = st.contentCut(d.questionTks)
		d.titleTks = st.contentCut(d.title)
		d.contentLtks = st.contentCut(d.content)
		d.contentSmLtks = st.contentSmCut(d.content)
		docs[i] = d
		docByID[d.id] = d
	}

	fields := []query.FieldBoost{
		{Name: "important_kwd", Boost: 30},
		{Name: "question_tks", Boost: 20},
		{Name: "title_tks", Boost: 10},
		{Name: "content_ltks", Boost: 2},
		{Name: "content_sm_ltks", Boost: 1},
	}
	ftsCols := []string{"important_kwd", "question_tks", "title_tks", "content_ltks", "content_sm_ltks"}

	type parityCase struct {
		dim      string
		text     string
		enhanced bool
		wantGold []string
		exclude  []string
		top1     string // if non-empty, assert field-weighted coarse Top-1 == top1 on both engines
	}

	long100 := strings.TrimSpace(strings.Repeat("xterm ", 99)) + " python"
	cases := []parityCase{
		{dim: "A1:zh-single-exact", text: "人工智能", wantGold: []string{"zh-ai", "zh-ai-ml"}, exclude: []string{"zh-cook", "zh-weather", "en-py"}, top1: "zh-ai"},
		{dim: "A2:en-single-exact", text: "python", wantGold: []string{"en-py"}, exclude: []string{"en-openai"}},
		{dim: "A3:zh-multi-or", text: "机器学习 自然语言处理", wantGold: []string{"zh-ai-ml", "zh-ml-only", "zh-nlp-only"}, exclude: []string{"zh-cook"}},
		{dim: "A4:en-multi-or", text: "machine learning data", wantGold: []string{"en-py", "en-ml", "en-data"}, exclude: []string{"en-openai"}},
		{dim: "A5:zh-title-only", text: "量子计算", wantGold: []string{"zh-title-only"}, exclude: []string{"zh-ai"}},
		{dim: "A6:en-title-only", text: "postgresql", wantGold: []string{"en-title-only"}},
		{dim: "A7:zh-kwd-only", text: "区块链", wantGold: []string{"zh-kwd-only"}},
		{dim: "A8:zh-q-tks-only", text: "智能合约", wantGold: []string{"zh-q-tks-only"}},
		{dim: "A9:zh-content", text: "红烧肉", wantGold: []string{"zh-cook", "zh-cook-weather"}, exclude: []string{"zh-ai"}},
		{dim: "A10:zh-subtoken", text: "深度学习", wantGold: []string{"zh-ai-ml"}},
		{dim: "B1:en-case", text: "OpenAI", wantGold: []string{"en-openai"}},
		{dim: "B2:zh-en-mix", text: "AI技术", wantGold: []string{"zh-en-mix"}},
		{dim: "B3:zh-fullwidth", text: "ＡＩ", wantGold: []string{"zh-en-mix", "zh-fw"}},
		{dim: "B4:zh-trad", text: "網絡安全", wantGold: []string{"zh-trad"}},
		{dim: "B5:en-oreilly", text: "o'reilly", wantGold: []string{"en-oreilly"}},
		{dim: "B6:en-cpp", text: "c++", wantGold: []string{"en-cpp"}},
		{dim: "D1:zh-minmatch", text: "机器学习 自然语言处理 深度学习 神经网络", enhanced: true, wantGold: []string{"zh-ai-ml"}, exclude: []string{"zh-ml-only", "zh-nlp-only"}},
		{dim: "D2:en-phrase", text: "neural network", enhanced: true, wantGold: []string{"en-phrase"}},
		{dim: "D3:en-prox", text: "large models", enhanced: true, wantGold: []string{"en-prox"}},
		{dim: "D4:zh-synonym", text: "电脑", enhanced: true, wantGold: []string{"zh-computer"}},
		{dim: "F1:punct-only", text: "？？？！！！"},
		{dim: "F2:long-100", text: long100, wantGold: []string{"en-py"}},
	}

	// Build PG script (1 TEMP TABLE + all queries).
	var pgSQL strings.Builder
	pgSQL.WriteString("CREATE TEMP TABLE pdocs (id text PRIMARY KEY, tsv tsvector);\n")
	for _, d := range docs {
		pgSQL.WriteString(fmt.Sprintf(`INSERT INTO pdocs VALUES (%s,
  setweight(to_tsvector('simple', %s), 'A') ||
  setweight(to_tsvector('simple', %s), 'B') ||
  setweight(to_tsvector('simple', %s), 'C') ||
  setweight(to_tsvector('simple', %s || ' ' || %s), 'D')
);
`, sqlQuote(d.id), sqlQuote(d.importantKwd), sqlQuote(d.questionTks), sqlQuote(d.titleTks), sqlQuote(d.contentLtks), sqlQuote(d.contentSmLtks)))
	}

	// Build SQLite FTS5 script (1 in-memory FTS5 table + all queries).
	var sqSQL strings.Builder
	sqSQL.WriteString("CREATE VIRTUAL TABLE fdocs USING fts5(id UNINDEXED, important_kwd, question_tks, title_tks, content_ltks, content_sm_ltks, tokenize='unicode61');\n")
	for _, d := range docs {
		sqSQL.WriteString(fmt.Sprintf("INSERT INTO fdocs VALUES (%s, %s, %s, %s, %s, %s);\n",
			sqlQuote(d.id), sqlQuote(d.importantKwd), sqlQuote(d.questionTks), sqlQuote(d.titleTks), sqlQuote(d.contentLtks), sqlQuote(d.contentSmLtks)))
	}

	plans := make([]query.Plan, len(cases))
	for idx, tc := range cases {
		plan := st.planner.Build(tc.text)
		plans[idx] = plan

		pgQ := pg.Translate(plan, pg.Config{Fields: fields})
		ftsQ := fts5.Translate(plan, fts5.Config{Columns: ftsCols, Fields: fields})

		if !tc.enhanced {
			pgExpr := pg.Simple(plan)
			ftsExpr := fts5.Simple(plan, fts5.Config{})
			if pgExpr == "" {
				pgSQL.WriteString(fmt.Sprintf("SELECT 'R|%d||0' WHERE false;\n", idx))
			} else {
				rankArr := pg.FormatRankWeights(pgQ.RankWeights)
				pgSQL.WriteString(fmt.Sprintf(
					"SELECT 'R', %d, id, ts_rank(%s::float4[], tsv, to_tsquery('simple', %s), 1) AS rk FROM pdocs WHERE tsv @@ to_tsquery('simple', %s) ORDER BY rk DESC, id ASC;\n",
					idx, sqlQuote(rankArr), sqlQuote(pgExpr), sqlQuote(pgExpr),
				))
			}
			if ftsExpr == "" {
				sqSQL.WriteString(fmt.Sprintf("SELECT 'R', %d, '', 0 WHERE 0;\n", idx))
			} else {
				bm25Args := formatBM25Weights("fdocs", ftsQ.ColumnWeights)
				sqSQL.WriteString(fmt.Sprintf(
					"SELECT 'R', %d, id, %s AS rk FROM fdocs WHERE fdocs MATCH %s ORDER BY rk ASC, id ASC;\n",
					idx, bm25Args, sqlQuote(ftsExpr),
				))
			}
		} else {
			if pgQ.TSQuery == "" || len(pgQ.Groups) == 0 {
				pgSQL.WriteString(fmt.Sprintf("SELECT 'R|%d||0' WHERE false;\n", idx))
			} else {
				rankArr := pg.FormatRankWeights(pgQ.RankWeights)
				var groupPreds []string
				for _, g := range pgQ.Groups {
					groupPreds = append(groupPreds, fmt.Sprintf("(tsv @@ to_tsquery('simple', %s))::int", sqlQuote(g)))
				}
				pgSQL.WriteString(fmt.Sprintf(
					"SELECT 'R', %d, id, ts_rank(%s::float4[], tsv, to_tsquery('simple', %s), 1) AS rk FROM pdocs WHERE tsv @@ to_tsquery('simple', %s) AND (%s) >= %d ORDER BY rk DESC, id ASC;\n",
					idx, sqlQuote(rankArr), sqlQuote(pgQ.TSQuery), sqlQuote(pgQ.TSQuery), strings.Join(groupPreds, " + "), pgQ.MinHits,
				))
			}

			if ftsQ.MatchExpr == "" || len(ftsQ.Groups) == 0 {
				sqSQL.WriteString(fmt.Sprintf("SELECT 'R', %d, '', 0 WHERE 0;\n", idx))
			} else {
				bm25Args := formatBM25Weights("fdocs", ftsQ.ColumnWeights)
				var unionParts []string
				for _, g := range ftsQ.Groups {
					unionParts = append(unionParts, fmt.Sprintf("SELECT rowid FROM fdocs WHERE fdocs MATCH %s", sqlQuote(g)))
				}
				sqSQL.WriteString(fmt.Sprintf(
					"WITH h(rid) AS (%s), passed(rid) AS (SELECT rid FROM h GROUP BY rid HAVING count(*) >= %d) SELECT 'R', %d, fdocs.id, %s AS rk FROM fdocs JOIN passed ON fdocs.rowid = passed.rid WHERE fdocs MATCH %s ORDER BY rk ASC, fdocs.id ASC;\n",
					strings.Join(unionParts, " UNION ALL "), ftsQ.MinHits, idx, bm25Args, sqlQuote(ftsQ.MatchExpr),
				))
			}
		}
	}

	pgOut, err := pgRun.exec(pgSQL.String())
	if err != nil {
		t.Fatalf("live PG corpus query failed: %v", err)
	}
	sqOut, err := sqRun.exec(sqSQL.String())
	if err != nil {
		t.Fatalf("live SQLite FTS5 corpus query failed: %v", err)
	}

	pgHits := parseEngineResults(t, pgOut)
	sqHits := parseEngineResults(t, sqOut)

	for idx, tc := range cases {
		pgIDs := pgHits[idx]
		sqIDs := sqHits[idx]

		pgSet := toStringSet(pgIDs)
		sqSet := toStringSet(sqIDs)
		if !reflect.DeepEqual(pgSet, sqSet) {
			t.Fatalf("[%s] PG vs FTS5 recall set mismatch: pg=%v fts5=%v", tc.dim, pgIDs, sqIDs)
		}

		for _, g := range tc.wantGold {
			if _, ok := pgSet[g]; !ok {
				t.Fatalf("[%s] missing gold doc %q in PG/FTS5 hits %v", tc.dim, g, pgIDs)
			}
		}
		for _, ex := range tc.exclude {
			if _, bad := pgSet[ex]; bad {
				t.Fatalf("[%s] unexpected excluded doc %q in hits %v", tc.dim, ex, pgIDs)
			}
		}
		if len(tc.wantGold) == 0 && tc.dim == "F1:punct-only" && len(pgIDs) != 0 {
			t.Fatalf("[%s] expected 0 hits for punctuation-only query, got %v", tc.dim, pgIDs)
		}

		if tc.top1 != "" {
			if len(pgIDs) == 0 || pgIDs[0] != tc.top1 || len(sqIDs) == 0 || sqIDs[0] != tc.top1 {
				t.Fatalf("[%s] field-weight coarse Top-1 mismatch: want %q, pg=%v fts5=%v", tc.dim, tc.top1, pgIDs, sqIDs)
			}
		}

		// Verify shared post-retrieval TokenScorer rerank consistency across PG & FTS5 pools.
		if len(pgIDs) > 1 {
			scorer := score.NewTokenScorerFromPlan(plans[idx], score.TokenScoreConfig{})
			reranked := rerankIDsByScore(scorer, pgIDs, docByID)
			ftsReranked := rerankIDsByScore(scorer, sqIDs, docByID)
			if !reflect.DeepEqual(reranked, ftsReranked) {
				t.Fatalf("[%s] reranked order diverged: pg=%v fts5=%v", tc.dim, reranked, ftsReranked)
			}
		}

		t.Logf("%-24s | PG hits=%2d | FTS5 hits=%2d | parity=OK | top=%v", tc.dim, len(pgIDs), len(sqIDs), pgIDs)
	}
}

func formatBM25Weights(table string, weights []float64) string {
	var parts []string
	parts = append(parts, table)
	for _, w := range weights {
		parts = append(parts, strconv.FormatFloat(w, 'g', -1, 64))
	}
	return "bm25(" + strings.Join(parts, ", ") + ")"
}

func parseEngineResults(t *testing.T, output string) map[int][]string {
	t.Helper()
	res := make(map[int][]string)
	for _, rawLine := range strings.Split(strings.TrimSpace(output), "\n") {
		line := strings.TrimSpace(rawLine)
		if line == "" {
			continue
		}
		cols := strings.Split(line, "|")
		if len(cols) < 4 || cols[0] != "R" {
			continue
		}
		idx, err := strconv.Atoi(cols[1])
		if err != nil {
			t.Fatalf("invalid row index in engine output %q: %v", line, err)
		}
		res[idx] = append(res[idx], cols[2])
	}
	return res
}

func toStringSet(items []string) map[string]struct{} {
	s := make(map[string]struct{}, len(items))
	for _, it := range items {
		s[it] = struct{}{}
	}
	return s
}

func rerankIDsByScore(scorer *score.TokenScorer, ids []string, docByID map[string]corpusDoc) []string {
	type scoredID struct {
		id string
		sc float64
	}
	items := make([]scoredID, len(ids))
	for i, id := range ids {
		d := docByID[id]
		var tokens []string
		tokens = append(tokens, strings.Fields(d.contentLtks)...)
		for r := 0; r < 2; r++ {
			tokens = append(tokens, strings.Fields(d.titleTks)...)
		}
		for r := 0; r < 5; r++ {
			tokens = append(tokens, strings.Fields(d.importantKwd)...)
		}
		for r := 0; r < 6; r++ {
			tokens = append(tokens, strings.Fields(d.questionTks)...)
		}
		items[i] = scoredID{id: id, sc: scorer.Score(tokens)}
	}
	sort.Slice(items, func(i, j int) bool {
		if math.Abs(items[i].sc-items[j].sc) > 1e-12 {
			return items[i].sc > items[j].sc
		}
		return items[i].id < items[j].id
	})
	out := make([]string, len(items))
	for i, it := range items {
		out[i] = it.id
	}
	// Verify valid error import isn't unused if edited later
	_ = errors.New
	return out
}
