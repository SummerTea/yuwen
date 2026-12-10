package weight

import (
	"embed"
	"encoding/json"
	"fmt"
	"sort"
	"strings"
)

//go:embed data/ner.json data/synonym.json data/stopwords.json
var defaultDataFS embed.FS

func loadDefaultNER() (map[string]string, error) {
	raw, err := defaultDataFS.ReadFile("data/ner.json")
	if err != nil {
		return nil, fmt.Errorf("%w: %w", ErrBadData, err)
	}
	var m map[string]string
	if err := json.Unmarshal(raw, &m); err != nil {
		return nil, fmt.Errorf("%w: ner.json: %w", ErrBadData, err)
	}
	return m, nil
}

func loadDefaultStopWords() (map[string]struct{}, error) {
	raw, err := defaultDataFS.ReadFile("data/stopwords.json")
	if err != nil {
		return nil, fmt.Errorf("%w: %w", ErrBadData, err)
	}
	var list []string
	if err := json.Unmarshal(raw, &list); err != nil {
		return nil, fmt.Errorf("%w: stopwords.json: %w", ErrBadData, err)
	}
	out := make(map[string]struct{}, len(list))
	for _, w := range list {
		w = strings.TrimSpace(w)
		if w != "" {
			out[w] = struct{}{}
		}
	}
	return out, nil
}

func loadDefaultSynonyms() (map[string][]string, error) {
	raw, err := defaultDataFS.ReadFile("data/synonym.json")
	if err != nil {
		return nil, fmt.Errorf("%w: %w", ErrBadData, err)
	}
	var rawMap map[string]json.RawMessage
	if err := json.Unmarshal(raw, &rawMap); err != nil {
		return nil, fmt.Errorf("%w: synonym.json: %w", ErrBadData, err)
	}

	keys := make([]string, 0, len(rawMap))
	for k := range rawMap {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	out := make(map[string][]string, len(rawMap))
	for _, origKey := range keys {
		nk := normalizeSynKey(origKey)
		if nk == "" {
			continue
		}
		var single string
		if err := json.Unmarshal(rawMap[origKey], &single); err == nil {
			vals := cleanSynSlice([]string{single})
			if len(vals) > 0 {
				out[nk] = mergeUniqueStrings(out[nk], vals)
			}
			continue
		}
		var list []string
		if err := json.Unmarshal(rawMap[origKey], &list); err == nil {
			vals := cleanSynSlice(list)
			if len(vals) > 0 {
				out[nk] = mergeUniqueStrings(out[nk], vals)
			}
			continue
		}
		return nil, fmt.Errorf("%w: synonym.json unexpected value for %q", ErrBadData, origKey)
	}
	return out, nil
}
