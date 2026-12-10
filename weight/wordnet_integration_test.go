//go:build integration

package weight

import (
	"os"
	"slices"
	"sync"
	"testing"
	"time"
)

func TestIntegrationRealWordNet3(t *testing.T) {
	wnDir := os.Getenv("YUWEN_TEST_WORDNET_DIR")
	if wnDir == "" {
		t.Skip("YUWEN_TEST_WORDNET_DIR is not set; skipping real WordNet 3.0 test")
	}
	if fi, err := os.Stat(wnDir); err != nil || !fi.IsDir() {
		t.Fatalf("YUWEN_TEST_WORDNET_DIR=%q invalid: %v", wnDir, err)
	}

	start := time.Now()
	syn, err := NewSynonym(SynonymConfig{
		WordNetFS: os.DirFS(wnDir),
	})
	if err != nil {
		t.Fatalf("NewSynonym with WordNetFS=%q failed: %v", wnDir, err)
	}
	t.Logf("pure-Go WordNet 3.0 fs.FS load took %v", time.Since(start))

	carSyns := syn.Lookup("car", 20)
	t.Logf("car synonyms (top20): %v", carSyns)
	if !slices.Contains(carSyns, "auto") || !slices.Contains(carSyns, "automobile") {
		t.Fatalf("expected 'auto' and 'automobile' in WordNet car synonyms, got %v", carSyns)
	}
	if slices.Contains(carSyns, "car") {
		t.Fatalf("car synonyms should exclude input word itself: %v", carSyns)
	}

	fastSyns := syn.Lookup("fast", 20)
	t.Logf("fast synonyms (top20): %v", fastSyns)
	if len(fastSyns) == 0 {
		t.Fatal("expected non-empty WordNet synonyms for 'fast'")
	}

	// noun.exc irregular inflection: "mice" -> "mouse" synset
	miceSyns := syn.Lookup("mice", 20)
	t.Logf("mice synonyms (top20): %v", miceSyns)
	if !slices.Contains(miceSyns, "mouse") {
		t.Fatalf("expected 'mouse' from noun.exc Morphy lookup for 'mice', got %v", miceSyns)
	}

	// verb Morphy: "running" -> "run" synset
	runSyns := syn.Lookup("running", 20)
	if len(runSyns) == 0 {
		t.Fatal("expected non-empty verb Morphy synonyms for 'running'")
	}

	// Verify strict determinism and race-freedom.
	first := syn.Lookup("engine", 8)
	second := syn.Lookup("engine", 8)
	if !slices.Equal(first, second) {
		t.Fatalf("non-deterministic WordNet lookup: %v vs %v", first, second)
	}

	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 50; i++ {
				_ = syn.Lookup("car", 8)
				_ = syn.Lookup("mice", 8)
				_ = syn.Lookup("performance", 8)
			}
		}()
	}
	wg.Wait()
}
