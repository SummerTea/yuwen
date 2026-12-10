//go:build integration

package query_test

import (
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"slices"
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

type scenarioSpec struct {
	name  string
	text  string
	pyTok []string
	pyFG  []string
	doc   corpusDoc
}

func common20Scenarios() []scenarioSpec {
	return []scenarioSpec{
		{
			name:  "tech_zh_en",
			text:  "请问如何配置PostgreSQL向量数据库检索？",
			pyTok: []string{"请问", "如何", "配置", "postgresql", "向量", "数据库", "检索"},
			pyFG:  []string{"请问", "如何", "配置", "postgresql", "向量", "数据", "库", "检索"},
			doc: corpusDoc{
				id:           "tech_zh_en",
				title:        "PostgreSQL 向量数据库检索配置指南",
				importantKwd: "PostgreSQL 向量数据库",
				content:      "本文介绍如何配置 PostgreSQL pgvector 向量数据库索引与混合检索参数。",
			},
		},
		{
			name:  "law_clause",
			text:  "中华人民共和国刑法第四十四条关于拘役期限的规定",
			pyTok: []string{"中华人民共和国", "刑法", "第四十四条", "关于", "拘役", "期限", "的", "规定"},
			pyFG:  []string{"中华", "人民共和国", "刑法", "第四十四", "条", "关于", "拘役", "期限", "的", "规定"},
			doc: corpusDoc{
				id:           "law_clause",
				title:        "中华人民共和国刑法 第四十四条",
				importantKwd: "刑法 第四十四条 拘役期限",
				content:      "中华人民共和国刑法第四十四条规定，拘役的刑期从判决执行之日起计算，判决执行以前先行羁押的，羁押一日折抵刑期一日。",
			},
		},
		{
			name:  "finance_stock",
			text:  "中集环科301559年报净利润同比增长多少",
			pyTok: []string{"中集环科", "301559", "年报", "净利润", "同比", "增长", "多少"},
			pyFG:  []string{"中集环科", "301559", "年报", "净", "利润", "同比", "增长", "多少"},
			doc: corpusDoc{
				id:           "finance_stock",
				title:        "中集环科(301559)年度财务报告摘要",
				importantKwd: "中集环科 301559 年报",
				content:      "中集环科 301559 发布年报显示，报告期内公司实现归属于上市公司股东的净利润同比增长 12.4%。",
			},
		},
		{
			name:  "medical_qa",
			text:  "糖尿病患者服用二甲双胍有哪些不良反应和注意事项",
			pyTok: []string{"糖尿病", "患者", "服用", "二甲", "双", "胍", "有", "哪些", "不良反应", "和", "注意事项"},
			pyFG:  []string{"糖尿", "病", "患者", "服用", "二甲", "双", "胍", "有", "哪些", "不良", "反应", "和", "注意", "事项"},
			doc: corpusDoc{
				id:           "medical_qa",
				title:        "二甲双胍片临床用药指南",
				importantKwd: "糖尿病 二甲双胍 不良反应",
				content:      "2型糖尿病患者服用盐酸二甲双胍片时需留意常见胃肠道不良反应及乳酸酸中毒等用药注意事项。",
			},
		},
		{
			name:  "ecommerce_spec",
			text:  "iPhone15ProMax 256GB和华为Mate60Pro拍照续航对比",
			pyTok: []string{"iphone15promax", "256gb", "和", "华为", "mate60pro", "拍照", "续航", "对比"},
			pyFG:  []string{"iphone15promax", "25", "6", "g", "b", "和", "华为", "mate60pro", "拍照", "续航", "对比"},
			doc: corpusDoc{
				id:           "ecommerce_spec",
				title:        "iPhone15ProMax 256GB 与华为 Mate60Pro 深度评测",
				importantKwd: "iPhone15ProMax Mate60Pro 拍照 续航",
				content:      "本次对 iPhone15ProMax 256GB 版本和华为 Mate60Pro 的影像拍照画质与重度续航表现进行了全面对比测试。",
			},
		},
		{
			name:  "hr_policy",
			text:  "员工年假怎么申请，未休完的年假年底能不能折算工资呀？",
			pyTok: []string{"员工", "年假", "怎么", "申请", "未", "休", "完", "的", "年假", "年底", "能", "不能", "折算", "工资", "呀"},
			pyFG:  []string{"员工", "年假", "怎么", "申请", "未", "休", "完", "的", "年假", "年底", "能", "不能", "折算", "工资", "呀"},
			doc: corpusDoc{
				id:           "hr_policy",
				title:        "员工考勤与带薪年假管理制度",
				importantKwd: "员工年假 申请 折算工资",
				content:      "正式员工需提前在系统提交年假申请；当年未休完的法定年假，经审批后年底可按日工资标准折算发放补偿工资。",
			},
		},
		{
			name:  "trad_fullwidth",
			text:  "請問臺灣銀行企業網銀Ｕ盾驅動程式怎麼安裝？",
			pyTok: []string{"请问", "台湾银行", "企业网", "银", "u", "盾", "驱动程式", "怎么", "安装"},
			pyFG:  []string{"请问", "台湾", "银行", "企业", "网", "银", "u", "盾", "驱动", "程式", "怎么", "安装"},
			doc: corpusDoc{
				id:           "trad_fullwidth",
				title:        "台湾银行企业网银 U 盾驱动安装手册",
				importantKwd: "台湾银行 企业网银 U盾 驱动程序",
				content:      "使用台湾银行企业网银前，请先下载官方安全控件并完成 U 盾驱动程序安装与证书初始化。",
			},
		},
		{
			name:  "cn_person_names",
			text:  "欧阳修和苏轼在北宋文学史上的主要成就",
			pyTok: []string{"欧阳修", "和", "苏轼", "在", "北宋", "文学史", "上", "的", "主要", "成就"},
			pyFG:  []string{"欧阳", "修", "和", "苏轼", "在", "北宋", "文学", "史", "上", "的", "主要", "成就"},
			doc: corpusDoc{
				id:           "cn_person_names",
				title:        "北宋诗文革新运动与文学成就",
				importantKwd: "欧阳修 苏轼 北宋文学史",
				content:      "北宋中期，欧阳修大力倡导古文运动，此后苏轼在诗词散文方面均取得卓越文学成就，深刻影响北宋文学史进程。",
			},
		},
		{
			name:  "ops_troubleshoot",
			text:  "Kubernetes Pod报错CrashLoopBackOff以及OOMKilled(Exit Code 137)排查方法",
			pyTok: []string{"kubernet", "pod", "报错", "crashloopbackoff", "以及", "oomkil", "exit", "code", "137", "排查", "方法"},
			pyFG:  []string{"kubernet", "pod", "报错", "crashloopbackoff", "以及", "oomkil", "exit", "code", "137", "排查", "方法"},
			doc: corpusDoc{
				id:           "ops_troubleshoot",
				title:        "Kubernetes Pod 常见异常排查手册",
				importantKwd: "Kubernetes Pod CrashLoopBackOff OOMKilled 137",
				content:      "当 Kubernetes Pod 报错 CrashLoopBackOff 且退出状态为 OOMKilled (Exit Code 137) 时，建议排查容器内存上限与监控日志。",
			},
		},
		{
			name:  "code_symbols",
			text:  "Go 1.22 编译 c++ 静态库报 ld: warning /usr/local/lib 路径错误",
			pyTok: []string{"go", "1", "22", "编译", "c", "静态", "库", "报", "ld", "warn", "usr", "local", "lib", "路径", "错误"},
			pyFG:  []string{"go", "1", "22", "编译", "c", "静态", "库", "报", "ld", "warn", "usr", "local", "lib", "路径", "错误"},
			doc: corpusDoc{
				id:           "code_symbols",
				title:        "cgo 链接 C++ 静态库常见编译警告与路径修复",
				importantKwd: "cgo C++ 静态库 编译错误",
				content:      "使用 Go 1.22 编译封装 C++ 静态库时若出现 ld: warning 或 /usr/local/lib 路径错误，可检查 LDFLAGS 与标准库链接参数。",
			},
		},
		{
			name:  "multi_topic_zh",
			text:  "机器学习 深度学习 自然语言处理 知识图谱 检索增强生成",
			pyTok: []string{"机器学习", "深度学习", "自然语言", "处理", "知识", "图谱", "检索", "增强", "生成"},
			pyFG:  []string{"机器", "学习", "深度", "学习", "自然", "语言", "处理", "知识", "图谱", "检索", "增强", "生成"},
			doc: corpusDoc{
				id:           "multi_topic_zh",
				title:        "大模型与智能检索技术全景综述",
				importantKwd: "机器学习 深度学习 自然语言处理 知识图谱 检索增强生成",
				content:      "现代人工智能知识问答融合机器学习、深度学习、自然语言处理、知识图谱与检索增强生成核心技术。",
			},
		},
		{
			name:  "en_tech_qa",
			text:  "How does reciprocal rank fusion improve hybrid vector and full-text search?",
			pyTok: []string{"how", "doe", "reciproc", "rank", "fusion", "improv", "hybrid", "vector", "and", "full", "text", "search"},
			pyFG:  []string{"how", "doe", "reciproc", "rank", "fusion", "improv", "hybrid", "vector", "and", "full", "text", "search"},
			doc: corpusDoc{
				id:           "en_tech_qa",
				title:        "Hybrid Search Architectures with Reciprocal Rank Fusion",
				importantKwd: "reciprocal rank fusion hybrid search",
				content:      "Reciprocal rank fusion merges candidate lists from dense vector retrieval and full-text search without score calibration.",
			},
		},
		{
			name:  "en_punct_hyphen",
			text:  "O'Reilly hands-on machine learning with scikit-learn and PyTorch",
			pyTok: []string{"o", "reilli", "hand", "on", "machin", "learn", "with", "scikit", "learn", "and", "pytorch"},
			pyFG:  []string{"o", "reilli", "hand", "on", "machin", "learn", "with", "scikit", "learn", "and", "pytorch"},
			doc: corpusDoc{
				id:           "en_punct_hyphen",
				title:        "O'Reilly Hands-On Machine Learning Guide",
				importantKwd: "O'Reilly scikit-learn PyTorch",
				content:      "This O'Reilly hands-on machine learning book covers practical workflows using scikit-learn and PyTorch.",
			},
		},
		{
			name:  "en_wordnet_syn",
			text:  "fast car engine performance tuning guide",
			pyTok: []string{"fast", "car", "engin", "perform", "tune", "guid"},
			pyFG:  []string{"fast", "car", "engin", "perform", "tune", "guid"},
			doc: corpusDoc{
				id:           "en_wordnet_syn",
				title:        "Automotive Performance Tuning Manual",
				importantKwd: "automobile engine tuning",
				content:      "This fast car engine performance tuning guide explains air intake calibration and turbo boost control.",
			},
		},
		{
			name:  "gov_long_compound",
			text:  "关于加强中央企业国有资产监督管理委员会内部审计工作的指导意见",
			pyTok: []string{"关于", "加强", "中央", "企业", "国有资产", "监督管理", "委员会", "内部", "审计工作", "的", "指导", "意见"},
			pyFG:  []string{"关于", "加强", "中央", "企业", "国有", "资产", "监督", "管理", "委员", "会", "内部", "审计", "工作", "的", "指导", "意见"},
			doc: corpusDoc{
				id:           "gov_long_compound",
				title:        "关于加强中央企业内部审计工作的指导意见",
				importantKwd: "国有资产 监督管理 内部审计",
				content:      "国务院国有资产监督管理委员会印发关于加强中央企业内部审计工作的指导意见，健全风险防控体系。",
			},
		},
		{
			name:  "short_token_merge",
			text:  "多 工位 CNC 加工 中心 A 级 精度 标准",
			pyTok: []string{"多", "工位", "cnc", "加工", "中心", "a", "级", "精度", "标准"},
			pyFG:  []string{"多", "工位", "cnc", "加工", "中心", "a", "级", "精度", "标准"},
			doc: corpusDoc{
				id:           "short_token_merge",
				title:        "多工位 CNC 加工中心精度验收标准",
				importantKwd: "多工位 CNC 加工中心 精度标准",
				content:      "本标准规定了多工位 CNC 数控加工中心达到 A 级定位精度所需的检验流程与技术参数。",
			},
		},
		{
			name:  "finance_numbers",
			text:  "2025年第一季度营收12.5亿元同比增长18.6%",
			pyTok: []string{"2025", "年", "第一季度", "营", "收", "12", "5", "亿元", "同比", "增长", "186"},
			pyFG:  []string{"2025", "年", "第一", "季度", "营", "收", "12", "5", "亿元", "同比", "增长", "186"},
			doc: corpusDoc{
				id:           "finance_numbers",
				title:        "2025年第一季度经营业绩公告",
				importantKwd: "2025 第一季度 营收 同比增长",
				content:      "公司 2025 年第一季度实现营业收入 12.5 亿元人民币，相比上年同期同比增长 18.6%。",
			},
		},
		{
			name:  "support_short",
			text:  "订单已付款为什么一直显示待发货",
			pyTok: []string{"订单", "已", "付款", "为什么", "一直", "显示", "待", "发货"},
			pyFG:  []string{"订单", "已", "付款", "为", "什么", "一直", "显示", "待", "发货"},
			doc: corpusDoc{
				id:           "support_short",
				title:        "订单支付后发货状态说明",
				importantKwd: "已付款 待发货 订单物流",
				content:      "如果您的订单已完成付款但页面一直显示待发货，通常是仓库正在打包核验出库，请耐心等待物流揽收更新。",
			},
		},
		{
			name:  "latin_diacritics",
			text:  "résumés cafés naïve PostgreSQL configuration",
			pyTok: []string{"r", "é", "sum", "és", "caf", "és", "na", "ï", "ve", "postgresql", "configur"},
			pyFG:  []string{"r", "é", "sum", "és", "caf", "és", "na", "ï", "ve", "postgresql", "configur"},
			doc: corpusDoc{
				id:           "latin_diacritics",
				title:        "Accented Unicode Text Configuration",
				importantKwd: "résumés cafés naïve",
				content:      "Storing résumés, cafés and naïve string tokens cleanly requires proper PostgreSQL configuration.",
			},
		},
		{
			name:  "noisy_emoji_url",
			text:  "【重要通知】2026年Q1 OKR评审！！！😊详见 https://example.com/okr",
			pyTok: []string{"重要", "通知", "2026", "年", "q1", "okr", "评审", "详见", "http", "exampl", "com", "okr"},
			pyFG:  []string{"重要", "通知", "2026", "年", "q1", "okr", "评审", "详见", "http", "exampl", "com", "okr"},
			doc: corpusDoc{
				id:           "noisy_emoji_url",
				title:        "2026年Q1 OKR季度评审重要通知",
				importantKwd: "2026 Q1 OKR 评审",
				content:      "重要通知：请各研发部门准时参加 2026 年 Q1 OKR 评审会议，材料详见内部文档 https://example.com/okr 。",
			},
		},
	}
}

func initScenarioStack(t *testing.T) *testStack {
	t.Helper()
	dictPath := os.Getenv("YUWEN_TEST_HUQIE_TXT")
	if dictPath == "" {
		t.Skip("set YUWEN_TEST_HUQIE_TXT to run 20-scenario RAGFlow consolidation test")
	}
	wnDir := os.Getenv("YUWEN_TEST_WORDNET_DIR")

	seg, err := tokenize.New(tokenize.Config{
		DictPath:   dictPath,
		CachePath:  filepath.Join(t.TempDir(), "huqie.trie"),
		WordNetDir: wnDir,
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

	synCfg := weight.SynonymConfig{}
	if wnDir != "" {
		synCfg.WordNetFS = os.DirFS(wnDir)
	}
	syn, err := weight.NewSynonym(synCfg)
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

func TestScenarioComparisonAgainstRAGFlow(t *testing.T) {
	st := initScenarioStack(t)
	wnLoaded := os.Getenv("YUWEN_TEST_WORDNET_DIR") != ""

	fields := []query.FieldBoost{
		{Name: "important_kwd", Boost: 30},
		{Name: "question_tks", Boost: 20},
		{Name: "title_tks", Boost: 10},
		{Name: "content_ltks", Boost: 2},
		{Name: "content_sm_ltks", Boost: 1},
	}
	ftsCols := []string{"important_kwd", "question_tks", "title_tks", "content_ltks", "content_sm_ltks"}

	scenarios := common20Scenarios()
	pureZHSets := map[string]bool{
		"law_clause":        true,
		"finance_stock":     true,
		"medical_qa":        true,
		"hr_policy":         true,
		"cn_person_names":   true,
		"multi_topic_zh":    true,
		"gov_long_compound": true,
		"short_token_merge": true,
		"support_short":     true,
	}

	for _, sc := range scenarios {
		goTok := st.seg.SegmentStrings(sc.text)
		goFG := st.seg.FineGrained(goTok)
		jaccard := tokenJaccard(goTok, sc.pyTok)

		if pureZHSets[sc.name] && jaccard < 0.70 {
			t.Fatalf("[%s] pure-ZH tokenization diverged too far from RAGFlow: jacc=%.2f go=%v py=%v", sc.name, jaccard, goTok, sc.pyTok)
		}

		plan := st.planner.Build(sc.text)
		if plan.IsEmpty() {
			t.Fatalf("[%s] produced empty plan for %q", sc.name, sc.text)
		}

		switch sc.name {
		case "latin_diacritics":
			// C++ rag_analyzer preserves accented words whole rather than shattering them.
			if !slices.Contains(goTok, "résumés") || !slices.Contains(goTok, "cafés") || !slices.Contains(goTok, "naïve") {
				t.Fatalf("[latin_diacritics] expected C++ analyzer to preserve accented words whole, got %v", goTok)
			}
		case "noisy_emoji_url", "ops_troubleshoot", "code_symbols":
			if plan.Language != normalize.LangZH {
				t.Fatalf("[%s] expected LangZH for mixed CJK+ASCII query, got %q", sc.name, plan.Language)
			}
		case "finance_stock":
			if gotNER := st.calc.NER("中集环科"); gotNER != "stock" {
				t.Fatalf("[finance_stock] expected NER(中集环科)=stock, got %q", gotNER)
			}
			if !slices.Contains(plan.Keywords, "301559") {
				t.Fatalf("[finance_stock] expected 301559 in Keywords, got %v", plan.Keywords)
			}
			if syns := st.syn.Lookup("中集环科", 8); !slices.Contains(syns, "301559") {
				t.Fatalf("[finance_stock] expected embedded synonym 中集环科->301559, got %v", syns)
			}
		case "cn_person_names":
			if !slices.Contains(plan.Keywords, "欧阳修") || !slices.Contains(plan.Keywords, "苏轼") {
				t.Fatalf("[cn_person_names] expected person names in Keywords, got %v", plan.Keywords)
			}
		case "trad_fullwidth":
			joined := strings.Join(plan.SimpleTerms(), " ")
			if !strings.Contains(joined, "台湾银行") || !strings.Contains(joined, "安装") {
				t.Fatalf("[trad_fullwidth] expected TradToSimp+FullToHalf normalization in %q", joined)
			}
		case "en_wordnet_syn":
			if wnLoaded {
				var allSyns []string
				for _, c := range plan.Clauses {
					for _, tm := range c.Terms {
						allSyns = append(allSyns, tm.Synonyms...)
					}
				}
				if len(allSyns) == 0 {
					t.Fatalf("[en_wordnet_syn] expected real WordNet synonyms when YUWEN_TEST_WORDNET_DIR is set")
				}
			}
		}

		esQ := es.Translate(plan, es.Config{Fields: fields})
		pgQ := pg.Translate(plan, pg.Config{Fields: fields})
		ftsQ := fts5.Translate(plan, fts5.Config{Columns: ftsCols, Fields: fields})

		if esQ.QueryString == "" || pgQ.TSQuery == "" || ftsQ.MatchExpr == "" {
			t.Fatalf("[%s] empty dialect translation: es=%+v pg=%+v fts=%+v", sc.name, esQ, pgQ, ftsQ)
		}
		if esQ.MinHits != pgQ.MinHits || pgQ.MinHits != ftsQ.MinHits {
			t.Fatalf("[%s] MinHits mismatch: es=%d pg=%d fts=%d", sc.name, esQ.MinHits, pgQ.MinHits, ftsQ.MinHits)
		}
		if strings.Contains(esQ.QueryString, "'") || strings.Contains(esQ.QueryString, `""`) || strings.Contains(esQ.QueryString, "^0)") {
			t.Fatalf("[%s] invalid ES Lucene syntax: %q", sc.name, esQ.QueryString)
		}
		if strings.Contains(pgQ.TSQuery, "^") || strings.Contains(pgQ.TSQuery, ":A") {
			t.Fatalf("[%s] invalid PG tsquery boost leak: %q", sc.name, pgQ.TSQuery)
		}
		if strings.Count(ftsQ.MatchExpr, `"`)%2 != 0 {
			t.Fatalf("[%s] unbalanced quotes in FTS5 MATCH: %q", sc.name, ftsQ.MatchExpr)
		}

		t.Logf("%-18s | lang=%-2s | clauses=%2d | minHits=%d | tokJacc=%.2f | fg=%d/%d | esLen=%4d | pgLen=%4d | ftsLen=%4d",
			sc.name, plan.Language, len(plan.Clauses), pgQ.MinHits, jaccard, len(goFG), len(sc.pyFG),
			len(esQ.QueryString), len(pgQ.TSQuery), len(ftsQ.MatchExpr))
	}
}

func TestScenario20LivePGAndFTS5EndToEndRetrieval(t *testing.T) {
	st := initScenarioStack(t)
	pgRun := newPGRunner(t)
	sqRun := newSQLiteRunner(t)

	fields := []query.FieldBoost{
		{Name: "important_kwd", Boost: 30},
		{Name: "question_tks", Boost: 20},
		{Name: "title_tks", Boost: 10},
		{Name: "content_ltks", Boost: 2},
		{Name: "content_sm_ltks", Boost: 1},
	}
	ftsCols := []string{"important_kwd", "question_tks", "title_tks", "content_ltks", "content_sm_ltks"}

	scenarios := common20Scenarios()
	docs := make([]corpusDoc, len(scenarios))
	docByID := make(map[string]corpusDoc, len(scenarios))
	for i, sc := range scenarios {
		d := sc.doc
		d.importantKwd = st.contentCut(d.importantKwd)
		d.questionTks = st.contentCut(d.questionTks)
		d.titleTks = st.contentCut(d.title)
		d.contentLtks = st.contentCut(d.content)
		d.contentSmLtks = st.contentSmCut(d.content)
		docs[i] = d
		docByID[d.id] = d
	}

	var pgSQL strings.Builder
	pgSQL.WriteString("CREATE TEMP TABLE sc20_docs (id text PRIMARY KEY, tsv tsvector);\n")
	for _, d := range docs {
		pgSQL.WriteString(fmt.Sprintf(`INSERT INTO sc20_docs VALUES (%s,
  setweight(to_tsvector('simple', %s), 'A') ||
  setweight(to_tsvector('simple', %s), 'B') ||
  setweight(to_tsvector('simple', %s), 'C') ||
  setweight(to_tsvector('simple', %s || ' ' || %s), 'D')
);
`, sqlQuote(d.id), sqlQuote(d.importantKwd), sqlQuote(d.questionTks), sqlQuote(d.titleTks), sqlQuote(d.contentLtks), sqlQuote(d.contentSmLtks)))
	}

	var sqSQL strings.Builder
	sqSQL.WriteString("CREATE VIRTUAL TABLE sc20_fts USING fts5(id UNINDEXED, important_kwd, question_tks, title_tks, content_ltks, content_sm_ltks, tokenize='unicode61');\n")
	for _, d := range docs {
		sqSQL.WriteString(fmt.Sprintf("INSERT INTO sc20_fts VALUES (%s, %s, %s, %s, %s, %s);\n",
			sqlQuote(d.id), sqlQuote(d.importantKwd), sqlQuote(d.questionTks), sqlQuote(d.titleTks), sqlQuote(d.contentLtks), sqlQuote(d.contentSmLtks)))
	}

	type queryCheck struct {
		scName   string
		mode     string
		targetID string
		plan     query.Plan
	}
	var checks []queryCheck

	for _, sc := range scenarios {
		plan := st.planner.Build(sc.text)
		pgQ := pg.Translate(plan, pg.Config{Fields: fields})
		ftsQ := fts5.Translate(plan, fts5.Config{Columns: ftsCols, Fields: fields})

		// Mode 1: Simple
		simpleIdx := len(checks)
		checks = append(checks, queryCheck{scName: sc.name, mode: "simple", targetID: sc.doc.id, plan: plan})
		pgSimple := pg.Simple(plan)
		ftsSimple := fts5.Simple(plan, fts5.Config{})
		rankArr := pg.FormatRankWeights(pgQ.RankWeights)
		pgSQL.WriteString(fmt.Sprintf(
			"SELECT 'R', %d, id, ts_rank(%s::float4[], tsv, to_tsquery('simple', %s), 1) AS rk FROM sc20_docs WHERE tsv @@ to_tsquery('simple', %s) ORDER BY rk DESC, id ASC;\n",
			simpleIdx, sqlQuote(rankArr), sqlQuote(pgSimple), sqlQuote(pgSimple),
		))
		sqSQL.WriteString(fmt.Sprintf(
			"SELECT 'R', %d, id, %s AS rk FROM sc20_fts WHERE sc20_fts MATCH %s ORDER BY rk ASC, id ASC;\n",
			simpleIdx, formatBM25Weights("sc20_fts", ftsQ.ColumnWeights), sqlQuote(ftsSimple),
		))

		// Mode 2: Enhanced (MinHits + Groups + Proximity + Synonyms)
		enhIdx := len(checks)
		checks = append(checks, queryCheck{scName: sc.name, mode: "enhanced", targetID: sc.doc.id, plan: plan})
		var groupPreds []string
		var unionParts []string
		for _, g := range pgQ.Groups {
			groupPreds = append(groupPreds, fmt.Sprintf("(tsv @@ to_tsquery('simple', %s))::int", sqlQuote(g)))
		}
		for _, g := range ftsQ.Groups {
			unionParts = append(unionParts, fmt.Sprintf("SELECT rowid FROM sc20_fts WHERE sc20_fts MATCH %s", sqlQuote(g)))
		}
		pgSQL.WriteString(fmt.Sprintf(
			"SELECT 'R', %d, id, ts_rank(%s::float4[], tsv, to_tsquery('simple', %s), 1) AS rk FROM sc20_docs WHERE tsv @@ to_tsquery('simple', %s) AND (%s) >= %d ORDER BY rk DESC, id ASC;\n",
			enhIdx, sqlQuote(rankArr), sqlQuote(pgQ.TSQuery), sqlQuote(pgQ.TSQuery), strings.Join(groupPreds, " + "), pgQ.MinHits,
		))
		sqSQL.WriteString(fmt.Sprintf(
			"WITH h(rid) AS (%s), passed(rid) AS (SELECT rid FROM h GROUP BY rid HAVING count(*) >= %d) SELECT 'R', %d, sc20_fts.id, %s AS rk FROM sc20_fts JOIN passed ON sc20_fts.rowid = passed.rid WHERE sc20_fts MATCH %s ORDER BY rk ASC, sc20_fts.id ASC;\n",
			strings.Join(unionParts, " UNION ALL "), ftsQ.MinHits, enhIdx, formatBM25Weights("sc20_fts", ftsQ.ColumnWeights), sqlQuote(ftsQ.MatchExpr),
		))
	}

	pgOut, err := pgRun.exec(pgSQL.String())
	if err != nil {
		t.Fatalf("live PG 20-scenario query execution failed: %v", err)
	}
	sqOut, err := sqRun.exec(sqSQL.String())
	if err != nil {
		t.Fatalf("live SQLite FTS5 20-scenario query execution failed: %v", err)
	}

	pgHits := parseEngineResults(t, pgOut)
	sqHits := parseEngineResults(t, sqOut)

	for idx, ck := range checks {
		pgIDs := pgHits[idx]
		sqIDs := sqHits[idx]

		pgSet := toStringSet(pgIDs)
		sqSet := toStringSet(sqIDs)
		if !reflect.DeepEqual(pgSet, sqSet) {
			t.Fatalf("[%s/%s] PG vs FTS5 recall mismatch: pg=%v fts5=%v", ck.scName, ck.mode, pgIDs, sqIDs)
		}
		if _, ok := pgSet[ck.targetID]; !ok {
			t.Fatalf("[%s/%s] target document %q missed in recalled pool %v", ck.scName, ck.mode, ck.targetID, pgIDs)
		}

		scorer := score.NewTokenScorerFromPlan(ck.plan, score.TokenScoreConfig{})
		pgReranked := rerankIDsByScore(scorer, pgIDs, docByID)
		ftsReranked := rerankIDsByScore(scorer, sqIDs, docByID)
		if !reflect.DeepEqual(pgReranked, ftsReranked) {
			t.Fatalf("[%s/%s] TokenScorer reranked order diverged: pg=%v fts5=%v", ck.scName, ck.mode, pgReranked, ftsReranked)
		}
		if pgReranked[0] != ck.targetID {
			t.Fatalf("[%s/%s] expected Top-1=%q after rerank, got %v", ck.scName, ck.mode, ck.targetID, pgReranked)
		}

		t.Logf("%-18s | %-8s | hits=%2d | parity=OK | top1=%s", ck.scName, ck.mode, len(pgIDs), pgReranked[0])
	}
}

func tokenJaccard(a, b []string) float64 {
	if len(a) == 0 && len(b) == 0 {
		return 1.0
	}
	sa := toStringSet(a)
	sb := toStringSet(b)
	inter := 0
	for k := range sa {
		if _, ok := sb[k]; ok {
			inter++
		}
	}
	union := len(sa) + len(sb) - inter
	if union == 0 {
		return 1.0
	}
	return float64(inter) / float64(union)
}
