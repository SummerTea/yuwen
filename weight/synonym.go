// Copyright 2025 The InfiniFlow Authors. All Rights Reserved.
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
// RAGFlow internal/service/nlp/synonym.go.

package weight

import (
	"io/fs"
	"regexp"
	"sort"
	"strings"
)

const defaultSynonymTopN = 8

var reAlphaLower = regexp.MustCompile(`^[a-z]+$`)

// SynonymConfig configures a [Synonym] lookup instance.
type SynonymConfig struct {
	DisableDefault bool                // If true, omit embedded synonym.json
	Entries        map[string][]string // Custom or overriding synonym mappings
	WordNetFS      fs.FS               // Optional WordNet 3.0 filesystem for English fallback
	DefaultTopN    int                 // Default max results when topN <= 0 (defaults to 8)
}

// SynonymOverlay describes immutable updates applied via [Synonym.WithOverlay].
type SynonymOverlay struct {
	Set    map[string][]string
	Remove []string
}

// Synonym provides immutable dictionary and optional WordNet synonym lookup.
// It is safe for concurrent use after construction.
type Synonym struct {
	dict        map[string][]string
	wordNet     *WordNet
	defaultTopN int
}

// NewSynonym constructs a Synonym store from cfg.
func NewSynonym(cfg SynonymConfig) (*Synonym, error) {
	dict := make(map[string][]string)
	if !cfg.DisableDefault {
		defDict, err := loadDefaultSynonyms()
		if err != nil {
			return nil, err
		}
		for k, v := range defDict {
			dict[k] = v
		}
	}

	if len(cfg.Entries) > 0 {
		keys := make([]string, 0, len(cfg.Entries))
		for k := range cfg.Entries {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			nk := normalizeSynKey(k)
			if nk == "" {
				continue
			}
			vals := cleanSynSlice(cfg.Entries[k])
			if len(vals) > 0 {
				dict[nk] = vals
			}
		}
	}

	var wn *WordNet
	if cfg.WordNetFS != nil {
		var err error
		wn, err = NewWordNet(cfg.WordNetFS)
		if err != nil {
			return nil, err
		}
	}

	topN := cfg.DefaultTopN
	if topN <= 0 {
		topN = defaultSynonymTopN
	}

	return &Synonym{
		dict:        dict,
		wordNet:     wn,
		defaultTopN: topN,
	}, nil
}

// Lookup returns up to topN synonyms for term (defaulting to DefaultTopN when
// topN <= 0). Returned slices are fresh copies owned by the caller.
func (s *Synonym) Lookup(term string, topN int) []string {
	if s == nil || term == "" {
		return nil
	}
	if topN <= 0 {
		topN = s.defaultTopN
	}

	key := normalizeSynKey(term)
	if key == "" {
		return nil
	}

	if res, ok := s.dict[key]; ok && len(res) > 0 {
		n := min(topN, len(res))
		out := make([]string, n)
		copy(out, res[:n])
		return out
	}

	if s.wordNet != nil && reAlphaLower.MatchString(key) {
		wnRes := s.wordNet.Synonyms(key)
		if len(wnRes) > topN {
			return wnRes[:topN]
		}
		return wnRes
	}
	return nil
}

// WithOverlay returns a new Synonym store applying ov on top of the receiver's
// entries without mutating the receiver.
func (s *Synonym) WithOverlay(ov SynonymOverlay) *Synonym {
	if s == nil {
		return nil
	}
	next := make(map[string][]string, len(s.dict)+len(ov.Set))
	for k, v := range s.dict {
		copied := make([]string, len(v))
		copy(copied, v)
		next[k] = copied
	}
	for _, r := range ov.Remove {
		if nk := normalizeSynKey(r); nk != "" {
			delete(next, nk)
		}
	}
	if len(ov.Set) > 0 {
		keys := make([]string, 0, len(ov.Set))
		for k := range ov.Set {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			nk := normalizeSynKey(k)
			if nk == "" {
				continue
			}
			vals := cleanSynSlice(ov.Set[k])
			if len(vals) == 0 {
				delete(next, nk)
			} else {
				next[nk] = vals
			}
		}
	}
	return &Synonym{
		dict:        next,
		wordNet:     s.wordNet,
		defaultTopN: s.defaultTopN,
	}
}

func normalizeSynKey(s string) string {
	trimmed := strings.TrimSpace(reSpaceRun.ReplaceAllString(s, " "))
	return strings.ToLower(trimmed)
}

func cleanSynSlice(in []string) []string {
	if len(in) == 0 {
		return nil
	}
	seen := make(map[string]struct{}, len(in))
	out := make([]string, 0, len(in))
	for _, item := range in {
		item = strings.TrimSpace(item)
		if item == "" {
			continue
		}
		if _, dup := seen[item]; dup {
			continue
		}
		seen[item] = struct{}{}
		out = append(out, item)
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

func mergeUniqueStrings(base, add []string) []string {
	if len(base) == 0 {
		return add
	}
	seen := make(map[string]struct{}, len(base)+len(add))
	out := make([]string, 0, len(base)+len(add))
	for _, item := range base {
		seen[item] = struct{}{}
		out = append(out, item)
	}
	for _, item := range add {
		if _, dup := seen[item]; dup {
			continue
		}
		seen[item] = struct{}{}
		out = append(out, item)
	}
	return out
}
