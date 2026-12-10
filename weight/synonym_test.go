package weight

import (
	"reflect"
	"sync"
	"testing"
)

func TestSynonymLookupDefaultOverlayAndWordNet(t *testing.T) {
	syn, err := NewSynonym(SynonymConfig{
		WordNetFS: buildSyntheticWordNetFS(),
		Entries: map[string][]string{
			"RAG": {"Retrieval-Augmented Generation", "检索增强生成"},
		},
	})
	if err != nil {
		t.Fatalf("NewSynonym failed: %v", err)
	}

	// Default embedded synonym.json entry
	stockSyns := syn.Lookup("阿为特", 8)
	if !reflect.DeepEqual(stockSyns, []string{"873693"}) {
		t.Fatalf("Lookup embedded stock synonym = %v, want [873693]", stockSyns)
	}
	// Caller owns returned slice
	stockSyns[0] = "mutated"
	if again := syn.Lookup("阿为特", 8); !reflect.DeepEqual(again, []string{"873693"}) {
		t.Fatalf("Lookup slice was mutated in place: %v", again)
	}

	// Custom entry case folding
	if got := syn.Lookup("  rag ", 1); !reflect.DeepEqual(got, []string{"Retrieval-Augmented Generation"}) {
		t.Fatalf("Lookup topN=1 = %v", got)
	}

	// WordNet fallback for lowercase alphabetic term absent from dict
	if got := syn.Lookup("car", 8); !reflect.DeepEqual(got, []string{"auto", "automobile", "motor car"}) {
		t.Fatalf("WordNet fallback got %v", got)
	}

	// Overlay immutability & concurrent lookup
	next := syn.WithOverlay(SynonymOverlay{
		Set:    map[string][]string{"向量": {"vector", "embedding"}},
		Remove: []string{"阿为特"},
	})
	if got := syn.Lookup("阿为特", 8); len(got) != 1 {
		t.Fatal("WithOverlay mutated receiver")
	}
	if got := next.Lookup("阿为特", 8); len(got) != 0 {
		t.Fatalf("expected removed key absent in overlay, got %v", got)
	}
	if got := next.Lookup("向量", 8); !reflect.DeepEqual(got, []string{"vector", "embedding"}) {
		t.Fatalf("overlay lookup 向量 = %v", got)
	}

	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 100; i++ {
				_ = next.Lookup("向量", 8)
				_ = next.Lookup("car", 8)
			}
		}()
	}
	wg.Wait()
}
