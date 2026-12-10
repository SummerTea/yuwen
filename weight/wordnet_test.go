package weight

import (
	"errors"
	"reflect"
	"testing"
	"testing/fstest"
)

func buildSyntheticWordNetFS() fstest.MapFS {
	emptyIdx := "  1 license header\n"
	emptyData := "  1 license header\n"
	return fstest.MapFS{
		"index.noun": &fstest.MapFile{Data: []byte(
			emptyIdx +
				"car n 1 1 @ 1 1 02958343\n" +
				"mouse n 1 1 @ 1 0 02330245\n",
		)},
		"data.noun": &fstest.MapFile{Data: []byte(
			emptyData +
				"02958343 06 n 04 car 0 auto 0 automobile 0 motor_car 0 001 @ 04524313 n 0000 | motor vehicle\n" +
				"02330245 05 n 02 mouse 0 rodent 0 000 | small rodent\n",
		)},
		"noun.exc": &fstest.MapFile{Data: []byte("mice mouse\n")},

		"index.verb": &fstest.MapFile{Data: []byte(
			emptyIdx +
				"run v 1 1 @ 1 1 01926311\n",
		)},
		"data.verb": &fstest.MapFile{Data: []byte(
			emptyData +
				"01926311 38 v 02 run 0 sprint 0 000 | move fast\n",
		)},

		"index.adj": &fstest.MapFile{Data: []byte(
			emptyIdx +
				"fast a 1 1 ! 1 0 00976508\n",
		)},
		"data.adj": &fstest.MapFile{Data: []byte(
			emptyData +
				"00976508 00 a 03 fast(a) 0 quick 0 rapid 0 000 | high speed\n",
		)},

		"index.adv": &fstest.MapFile{Data: []byte(emptyIdx)},
		"data.adv":  &fstest.MapFile{Data: []byte(emptyData)},
	}
}

func TestWordNetValidationAndLookup(t *testing.T) {
	if _, err := NewWordNet(nil); !errors.Is(err, ErrBadWordNet) {
		t.Fatalf("expected ErrBadWordNet for nil FS, got %v", err)
	}
	if _, err := NewWordNet(fstest.MapFS{}); !errors.Is(err, ErrBadWordNet) {
		t.Fatalf("expected ErrBadWordNet for incomplete FS, got %v", err)
	}

	wn, err := NewWordNet(buildSyntheticWordNetFS())
	if err != nil {
		t.Fatalf("NewWordNet failed: %v", err)
	}

	got := wn.Synonyms("cars") // plural via morphy 's' -> ''
	want := []string{"auto", "automobile", "car", "motor car"}
	// target was "cars", so "car" != "cars" -> included; if target is "car", "car" excluded
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("Synonyms(\"cars\") = %v, want %v", got, want)
	}

	gotBase := wn.Synonyms("Car")
	wantBase := []string{"auto", "automobile", "motor car"}
	if !reflect.DeepEqual(gotBase, wantBase) {
		t.Fatalf("Synonyms(\"Car\") = %v, want %v", gotBase, wantBase)
	}

	// Exception file irregular plural: mice -> mouse -> [mouse, rodent]
	gotExc := wn.Synonyms("mice")
	if !reflect.DeepEqual(gotExc, []string{"mouse", "rodent"}) {
		t.Fatalf("Synonyms(\"mice\") = %v", gotExc)
	}

	// Adj syntactic marker "(a)" stripped + inflection "faster" -> "fast"
	gotAdj := wn.Synonyms("faster")
	if !reflect.DeepEqual(gotAdj, []string{"fast", "quick", "rapid"}) {
		t.Fatalf("Synonyms(\"faster\") = %v", gotAdj)
	}
}
