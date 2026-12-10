//go:build integration

package query_test

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/SummerTea/yuwen/query"
	"github.com/SummerTea/yuwen/query/es"
	"github.com/SummerTea/yuwen/query/fts5"
	"github.com/SummerTea/yuwen/query/pg"
	"github.com/SummerTea/yuwen/score"
	"github.com/SummerTea/yuwen/tokenize"
	"github.com/SummerTea/yuwen/weight"
)

func TestEndToEndRetrievalPipelineWithHuqie(t *testing.T) {
	dictPath := os.Getenv("YUWEN_TEST_HUQIE_TXT")
	if dictPath == "" {
		t.Skip("set YUWEN_TEST_HUQIE_TXT to run end-to-end huqie integration test")
	}

	seg, err := tokenize.New(tokenize.Config{
		DictPath:  dictPath,
		CachePath: filepath.Join(t.TempDir(), "huqie.trie"),
	})
	if err != nil {
		t.Fatalf("tokenize.New failed: %v", err)
	}
	defer seg.Close()

	calc, err := weight.NewCalculator(weight.Config{
		Tokenizer:     seg,
		EnableSurname: true,
	})
	if err != nil {
		t.Fatalf("weight.NewCalculator failed: %v", err)
	}

	syn, err := weight.NewSynonym(weight.SynonymConfig{
		Entries: map[string][]string{
			"向量数据库": {"vector database", "向量库"},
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

	fields := []query.FieldBoost{
		{Name: "important_kwd", Boost: 30},
		{Name: "title_tks", Boost: 10},
		{Name: "content_ltks", Boost: 2},
	}

	queries := []string{
		"请问如何配置向量数据库检索？",
		"How to configure PostgreSQL full text search?",
		"Go语言RAGFlow检索引擎性能调优",
	}

	for _, rawQ := range queries {
		plan := planner.Build(rawQ)
		if plan.IsEmpty() {
			t.Fatalf("empty plan for %q", rawQ)
		}
		if len(plan.Keywords) == 0 || len(plan.QueryTerms) == 0 {
			t.Fatalf("missing keywords or query terms for %q: %+v", rawQ, plan)
		}

		esQ := es.Translate(plan, es.Config{Fields: fields})
		pgQ := pg.Translate(plan, pg.Config{Fields: fields})
		ftsQ := fts5.Translate(plan, fts5.Config{
			Columns: []string{"title_tks", "content_ltks"},
			Fields:  fields,
		})

		if esQ.QueryString == "" || pgQ.TSQuery == "" || ftsQ.MatchExpr == "" {
			t.Fatalf("dialect produced empty query for %q: es=%+v pg=%+v fts=%+v", rawQ, esQ, pgQ, ftsQ)
		}
		if esQ.MinHits != pgQ.MinHits || pgQ.MinHits != ftsQ.MinHits {
			t.Fatalf("MinHits mismatch across dialects for %q: es=%d pg=%d fts=%d", rawQ, esQ.MinHits, pgQ.MinHits, ftsQ.MinHits)
		}
		if strings.Contains(pgQ.TSQuery, "^") || strings.Contains(pgQ.TSQuery, ":A") {
			t.Fatalf("PG TSQuery leaked query boosts: %q", pgQ.TSQuery)
		}
	}

	// Score relevant vs irrelevant documents end-to-end using huqie + scorer + Hybrid + RRF + MMR.
	plan := planner.Build("请问如何配置向量数据库检索？")
	scorer := score.NewTokenScorerFromPlan(plan, score.TokenScoreConfig{})

	docRelevant := seg.SegmentStrings("本文详细介绍向量数据库检索参数配置与索引优化方法")
	docIrrelevant := seg.SegmentStrings("今天天气晴朗适合去公园散步和拍照")

	tokenScores := scorer.ScoreBatch([][]string{docRelevant, docIrrelevant})
	if len(tokenScores) != 2 || tokenScores[0] <= tokenScores[1] {
		t.Fatalf("expected relevant doc token score > irrelevant, got %v", tokenScores)
	}

	qVec := []float32{0.9, 0.4, 0.1}
	docVecs := [][]float32{
		{0.85, 0.45, 0.1},
		{0.1, 0.0, 0.9},
	}
	vecScores := score.BatchCosine(qVec, docVecs)
	hybrid := score.Hybrid(tokenScores, vecScores, 0.4, 0.6)
	if len(hybrid) != 2 || hybrid[0] <= hybrid[1] {
		t.Fatalf("expected relevant hybrid score > irrelevant, got %v", hybrid)
	}

	rrf := score.RRF([][]string{{"rel", "irrel"}, {"rel", "irrel"}}, 60)
	if len(rrf) != 2 || rrf[0].ID != "rel" {
		t.Fatalf("expected RRF top result 'rel', got %+v", rrf)
	}

	mmrOrder := score.MMR(qVec, docVecs, 0.6, 2)
	if len(mmrOrder) != 2 || mmrOrder[0] != 0 {
		t.Fatalf("expected MMR first pick index 0, got %v", mmrOrder)
	}
}
