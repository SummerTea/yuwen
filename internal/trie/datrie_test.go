package trie

import (
	"errors"
	"fmt"
	"math/rand"
	"reflect"
	"sort"
	"strings"
	"sync"
	"testing"
)

type naivelyIndexed struct {
	nodes []naiveNode
}

type naiveNode struct {
	next  map[byte]int32
	value int32
}

func newNaiveTrie(keys []string, values []int32) *naivelyIndexed {
	t := &naivelyIndexed{nodes: []naiveNode{{next: map[byte]int32{}, value: -1}}}
	for i, key := range keys {
		node := int32(0)
		for j := 0; j < len(key); j++ {
			next, ok := t.nodes[node].next[key[j]]
			if !ok {
				t.nodes = append(t.nodes, naiveNode{next: map[byte]int32{}, value: -1})
				next = int32(len(t.nodes) - 1)
				t.nodes[node].next[key[j]] = next
			}
			node = next
		}
		t.nodes[node].value = values[i]
	}
	return t
}

func (t *naivelyIndexed) matches(s string, i int) [][2]int32 {
	var out [][2]int32
	node := int32(0)
	for j := i; j < len(s); j++ {
		next, ok := t.nodes[node].next[s[j]]
		if !ok {
			break
		}
		node = next
		if v := t.nodes[node].value; v >= 0 {
			out = append(out, [2]int32{int32(j + 1), v})
		}
	}
	return out
}

func daMatches(t *DoubleArray, s string, i int) [][2]int32 {
	var out [][2]int32
	node := uint32(0)
	for j := i; j < len(s); j++ {
		next, ok := t.Step(node, s[j])
		if !ok {
			break
		}
		node = next
		if v, ok := t.Value(node); ok {
			out = append(out, [2]int32{int32(j + 1), v})
		}
	}
	return out
}

func sameMatches(t *testing.T, want, got [][2]int32) {
	t.Helper()
	if len(want) != len(got) {
		t.Fatalf("match count: want %v, got %v", want, got)
	}
	for i := range want {
		if want[i] != got[i] {
			t.Fatalf("match %d: want %v, got %v (all: want %v, got %v)", i, want[i], got[i], want, got)
		}
	}
}

func daTestKeys() []string {
	keys := []string{"a", "ab", "abc", "abcd", "b", "ba", "d", "da", "▁the", "▁they", "▁their", "中", "中文", "中文分"}
	for b := 1; b < 256; b++ {
		keys = append(keys, fmt.Sprintf("k%c%s", byte(b), strings.Repeat("x", b%5)))
	}
	return keys
}

func TestDoubleArrayMatchesNaiveTrie(t *testing.T) {
	keys := daTestKeys()
	sort.Strings(keys)
	values := make([]int32, len(keys))
	for i := range values {
		values[i] = int32(i)
	}
	trie, err := Build(keys, values)
	if err != nil {
		t.Fatalf("build: %v", err)
	}
	naive := newNaiveTrie(keys, values)

	texts := []string{
		strings.Join(keys, ""),
		"▁they are ▁their ▁the abc abcd b da 中文分词",
		strings.Repeat("k\x01x", 8),
		"",
	}
	for _, text := range texts {
		for i := 0; i <= len(text); i++ {
			want := naive.matches(text, i)
			sameMatches(t, want, daMatches(trie, text, i))

			var gotCommon [][2]int32
			trie.CommonPrefixSearch(text, i, func(end int, val int32) bool {
				gotCommon = append(gotCommon, [2]int32{int32(end), val})
				return true
			})
			sameMatches(t, want, gotCommon)

			if gotHas, wantHas := trie.HasPrefixAt(text, i), len(want) > 0; gotHas != wantHas {
				t.Fatalf("HasPrefixAt(%d) = %v, want %v", i, gotHas, wantHas)
			}
		}
	}

	for idx, key := range keys {
		val, ok := trie.ExactMatch(key)
		if !ok || val != int32(idx) {
			t.Fatalf("ExactMatch(%q) = (%d, %v), want (%d, true)", key, val, ok, idx)
		}
	}
	if _, ok := trie.ExactMatch("nonexistent"); ok {
		t.Fatal("ExactMatch(nonexistent) should be false")
	}
	if _, ok := trie.ExactMatch(""); ok {
		t.Fatal("ExactMatch(\"\") should be false")
	}
	if n := trie.Len(); n >= 1<<20 {
		t.Fatalf("trie over %d keys took %d slots", len(keys), n)
	}
	if trie.ArrayBytes() != uint64(trie.Len())*4 {
		t.Fatalf("ArrayBytes = %d, want %d", trie.ArrayBytes(), uint64(trie.Len())*4)
	}

	// Early stop in CommonPrefixSearch
	var stopped [][2]int32
	trie.CommonPrefixSearch("abcd", 0, func(end int, val int32) bool {
		stopped = append(stopped, [2]int32{int32(end), val})
		return len(stopped) < 2
	})
	if len(stopped) != 2 {
		t.Fatalf("CommonPrefixSearch early stop got %d items, want 2", len(stopped))
	}
}

func TestDoubleArrayDuplicatesKeepFirstValue(t *testing.T) {
	trie, err := Build([]string{"dup", "other", "dup"}, []int32{7, 8, 9})
	if err != nil {
		t.Fatalf("build: %v", err)
	}
	if v, ok := trie.ExactMatch("dup"); !ok || v != 7 {
		t.Fatalf("duplicate key value: want 7, got %d (ok=%v)", v, ok)
	}
}

func TestDoubleArrayRejectsUnusableKeysAndNilGuards(t *testing.T) {
	cases := []struct {
		name   string
		keys   []string
		values []int32
		want   error
	}{
		{"no keys", nil, nil, ErrEmptyKey},
		{"empty key", []string{""}, []int32{0}, ErrEmptyKey},
		{"NUL key", []string{"a\x00b"}, []int32{0}, ErrNULKey},
		{"count differ", []string{"a"}, []int32{0, 1}, ErrMismatch},
		{"negative val", []string{"a"}, []int32{-1}, ErrNegativeValue},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := Build(tc.keys, tc.values); !errors.Is(err, tc.want) {
				t.Fatalf("got %v, want %v", err, tc.want)
			}
		})
	}

	var nilTrie *DoubleArray
	if nilTrie.Len() != 0 || nilTrie.ArrayBytes() != 0 {
		t.Fatal("nil trie Len/ArrayBytes should be 0")
	}
	if _, ok := nilTrie.ExactMatch("a"); ok {
		t.Fatal("nil trie ExactMatch should be false")
	}
	if nilTrie.HasPrefixAt("a", 0) {
		t.Fatal("nil trie HasPrefixAt should be false")
	}
	nilTrie.CommonPrefixSearch("a", 0, func(int, int32) bool {
		t.Fatal("nil trie should not invoke callback")
		return true
	})
}

func TestDoubleArrayRandomLookupsAndConcurrency(t *testing.T) {
	rng := rand.New(rand.NewSource(20261119))
	alphabet := []byte("abcdefg▁中")
	keys := make([]string, 0, 2000)
	seen := map[string]bool{}
	for len(keys) < 2000 {
		n := 1 + rng.Intn(5)
		key := make([]byte, n)
		for i := range key {
			key[i] = alphabet[rng.Intn(len(alphabet))]
		}
		if seen[string(key)] {
			continue
		}
		seen[string(key)] = true
		keys = append(keys, string(key))
	}
	values := make([]int32, len(keys))
	for i := range values {
		values[i] = int32(i)
	}
	trie, err := Build(keys, values)
	if err != nil {
		t.Fatalf("build: %v", err)
	}
	naive := newNaiveTrie(keys, values)

	for round := 0; round < 200; round++ {
		text := make([]byte, 40)
		for i := range text {
			text[i] = alphabet[rng.Intn(len(alphabet))]
		}
		s := string(text)
		for i := 0; i <= len(s); i++ {
			want := naive.matches(s, i)
			got := daMatches(trie, s, i)
			sameMatches(t, want, got)
			var cp [][2]int32
			trie.CommonPrefixSearch(s, i, func(end int, val int32) bool {
				cp = append(cp, [2]int32{int32(end), val})
				return true
			})
			if !reflect.DeepEqual(want, cp) {
				t.Fatalf("CommonPrefixSearch mismatch at %d: want %v got %v", i, want, cp)
			}
		}
	}

	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := 0; i < 200; i++ {
				k := keys[(id*31+i)%len(keys)]
				v, ok := trie.ExactMatch(k)
				if !ok || int(v) != (id*31+i)%len(keys) {
					t.Errorf("concurrent ExactMatch(%q) = (%d, %v)", k, v, ok)
					return
				}
			}
		}(g)
	}
	wg.Wait()
}
