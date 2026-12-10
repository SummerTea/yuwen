// Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Modified/derived for github.com/SummerTea/yuwen (package weight) from
// RAGFlow internal/service/nlp/wordnet.go to provide an immutable fs.FS loader.

package weight

import (
	"bufio"
	"fmt"
	"io/fs"
	"sort"
	"strconv"
	"strings"
)

const (
	wnNoun = "n"
	wnVerb = "v"
	wnAdj  = "a"
	wnAdv  = "r"
)

var (
	wnPosList = []string{wnNoun, wnVerb, wnAdj, wnAdv}
	wnFileMap = map[string]string{
		wnNoun: "noun",
		wnVerb: "verb",
		wnAdj:  "adj",
		wnAdv:  "adv",
	}
	wnMorphRules = map[string][][2]string{
		wnNoun: {
			{"s", ""},
			{"ses", "s"},
			{"ves", "f"},
			{"xes", "x"},
			{"zes", "z"},
			{"ches", "ch"},
			{"shes", "sh"},
			{"men", "man"},
			{"ies", "y"},
		},
		wnVerb: {
			{"s", ""},
			{"ies", "y"},
			{"es", "e"},
			{"es", ""},
			{"ed", "e"},
			{"ed", ""},
			{"ing", "e"},
			{"ing", ""},
		},
		wnAdj: {
			{"er", ""},
			{"est", ""},
			{"er", "e"},
			{"est", "e"},
		},
		wnAdv: {},
	}
)

// WordNet is an immutable in-memory WordNet 3.0 index and synset store loaded
// eagerly from an fs.FS at construction time.
type WordNet struct {
	exceptions map[string]map[string][]string
	index      map[string]map[string][]int
	synsets    map[string]map[int][]string
}

// NewWordNet eagerly loads WordNet 3.0 index, data, and optional exception
// files from fsys. It validates required files at construction time and does
// not retain fsys or open file handles after returning.
func NewWordNet(fsys fs.FS) (*WordNet, error) {
	if fsys == nil {
		return nil, fmt.Errorf("%w: nil filesystem", ErrBadWordNet)
	}

	wn := &WordNet{
		exceptions: make(map[string]map[string][]string, len(wnPosList)),
		index:      make(map[string]map[string][]int, len(wnPosList)),
		synsets:    make(map[string]map[int][]string, len(wnPosList)),
	}
	for _, pos := range wnPosList {
		wn.exceptions[pos] = make(map[string][]string)
		wn.index[pos] = make(map[string][]int)
		wn.synsets[pos] = make(map[int][]string)
	}

	if err := wn.loadExceptions(fsys); err != nil {
		return nil, err
	}
	if err := wn.loadIndexes(fsys); err != nil {
		return nil, err
	}
	if err := wn.loadData(fsys); err != nil {
		return nil, err
	}
	return wn, nil
}

func (wn *WordNet) loadExceptions(fsys fs.FS) error {
	for pos, suffix := range wnFileMap {
		name := suffix + ".exc"
		f, err := fsys.Open(name)
		if err != nil {
			continue // optional exception file
		}
		err = scanLines(f, func(line string) {
			fields := strings.Fields(line)
			if len(fields) < 2 {
				return
			}
			key := strings.ToLower(fields[0])
			bases := make([]string, len(fields)-1)
			for i, b := range fields[1:] {
				bases[i] = strings.ToLower(b)
			}
			wn.exceptions[pos][key] = bases
		})
		_ = f.Close()
		if err != nil {
			return fmt.Errorf("%w: reading %s: %w", ErrBadWordNet, name, err)
		}
	}
	return nil
}

func (wn *WordNet) loadIndexes(fsys fs.FS) error {
	for pos, suffix := range wnFileMap {
		name := "index." + suffix
		f, err := fsys.Open(name)
		if err != nil {
			return fmt.Errorf("%w: open %s: %w", ErrBadWordNet, name, err)
		}
		err = scanLines(f, func(line string) {
			if line == "" || line[0] == ' ' {
				return
			}
			fields := strings.Fields(line)
			if len(fields) < 7 {
				return
			}
			lemma := strings.ToLower(fields[0])
			nSynsets, err1 := strconv.Atoi(fields[2])
			nPointers, err2 := strconv.Atoi(fields[3])
			if err1 != nil || err2 != nil || nSynsets <= 0 || nPointers < 0 {
				return
			}
			// fields: lemma pos synset_cnt p_cnt [ptr...] sense_cnt tagsense_cnt [offset...]
			offsetStart := 4 + nPointers + 2
			if offsetStart > len(fields) {
				return
			}
			offsets := make([]int, 0, nSynsets)
			for i := 0; i < nSynsets && offsetStart+i < len(fields); i++ {
				if off, err := strconv.Atoi(fields[offsetStart+i]); err == nil {
					offsets = append(offsets, off)
				}
			}
			if len(offsets) > 0 {
				wn.index[pos][lemma] = offsets
			}
		})
		_ = f.Close()
		if err != nil {
			return fmt.Errorf("%w: reading %s: %w", ErrBadWordNet, name, err)
		}
	}
	return nil
}

func (wn *WordNet) loadData(fsys fs.FS) error {
	for pos, suffix := range wnFileMap {
		name := "data." + suffix
		f, err := fsys.Open(name)
		if err != nil {
			return fmt.Errorf("%w: open %s: %w", ErrBadWordNet, name, err)
		}
		err = scanLines(f, func(line string) {
			if line == "" || line[0] == ' ' {
				return
			}
			dataPart := line
			if bar := strings.IndexByte(line, '|'); bar >= 0 {
				dataPart = line[:bar]
			}
			fields := strings.Fields(dataPart)
			if len(fields) < 5 {
				return
			}
			offset, err1 := strconv.Atoi(fields[0])
			wCnt, err2 := strconv.ParseInt(fields[3], 16, 32)
			if err1 != nil || err2 != nil || wCnt <= 0 {
				return
			}
			lemmas := make([]string, 0, wCnt)
			idx := 4
			for i := 0; i < int(wCnt) && idx+1 < len(fields); i++ {
				lemma := fields[idx]
				if marker := strings.IndexByte(lemma, '('); marker >= 0 {
					lemma = lemma[:marker]
				}
				if lemma != "" {
					lemmas = append(lemmas, lemma)
				}
				idx += 2 // skip hex lex_id
			}
			if len(lemmas) > 0 {
				wn.synsets[pos][offset] = lemmas
			}
		})
		_ = f.Close()
		if err != nil {
			return fmt.Errorf("%w: reading %s: %w", ErrBadWordNet, name, err)
		}
	}
	return nil
}

func scanLines(f fs.File, fn func(string)) error {
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 64*1024), 4*1024*1024)
	for scanner.Scan() {
		fn(scanner.Text())
	}
	return scanner.Err()
}

// Synonyms returns sorted, deduplicated English synonyms for word from WordNet,
// applying Morphy inflection lookup across noun, verb, adjective, and adverb
// indexes while excluding word itself.
func (wn *WordNet) Synonyms(word string) []string {
	if wn == nil {
		return nil
	}
	target := strings.ToLower(strings.TrimSpace(word))
	if target == "" {
		return nil
	}

	synSet := make(map[string]struct{})
	for _, pos := range wnPosList {
		forms := wn.morphy(target, pos)
		for _, form := range forms {
			offsets := wn.index[pos][form]
			for _, off := range offsets {
				for _, lemma := range wn.synsets[pos][off] {
					norm := strings.ToLower(strings.ReplaceAll(lemma, "_", " "))
					norm = strings.TrimSpace(norm)
					if norm != "" && norm != target {
						synSet[norm] = struct{}{}
					}
				}
			}
		}
	}
	if len(synSet) == 0 {
		return nil
	}

	out := make([]string, 0, len(synSet))
	for s := range synSet {
		out = append(out, s)
	}
	sort.Strings(out)
	return out
}

func (wn *WordNet) morphy(form, pos string) []string {
	idxMap := wn.index[pos]
	candidates := []string{form}
	if exc, ok := wn.exceptions[pos][form]; ok {
		candidates = append(candidates, exc...)
	} else {
		for _, rule := range wnMorphRules[pos] {
			if strings.HasSuffix(form, rule[0]) {
				candidates = append(candidates, form[:len(form)-len(rule[0])]+rule[1])
			}
		}
	}

	seen := make(map[string]struct{}, len(candidates))
	out := make([]string, 0, len(candidates))
	for _, cand := range candidates {
		if _, ok := idxMap[cand]; !ok {
			continue
		}
		if _, dup := seen[cand]; dup {
			continue
		}
		seen[cand] = struct{}{}
		out = append(out, cand)
	}
	return out
}
