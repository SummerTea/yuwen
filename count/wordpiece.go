//
//  Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
//
//  Licensed under the Apache License, Version 2.0 (the "License");
//  you may not use this file except in compliance with the License.
//  You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
//  Unless required by applicable law or agreed to in writing, software
//  distributed under the License is distributed on an "AS IS" BASIS,
//  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//  See the License for the specific language governing permissions and
//  limitations under the License.
//
//  Modified/derived for github.com/SummerTea/yuwen (package count) from
//  RAGFlow internal/tokenizer/wordpiece.go: pure-Go stdlib accent stripper,
//  support for both vocab.txt and HuggingFace tokenizer.json WordPiece,
//  and caller-injected Source loading.

package count

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
	"unicode"

	"github.com/SummerTea/yuwen/internal/asset"
)

const defaultWordPieceMaxCharsPerWord = 100

// WordPieceConfig configures NewWordPiece for BERT WordPiece vocabularies
// (`vocab.txt` or HuggingFace `tokenizer.json` WordPiece).
type WordPieceConfig struct {
	Source                  Source
	ExpectedSHA1            string
	MaxBytes                int64
	UnkToken                string              // defaults to "[UNK]"
	ContinuingSubwordPrefix string              // defaults to "##"
	Lowercase               *bool               // defaults to true (for vocab.txt) or tokenizer.json normalizer
	StripAccents            *bool               // defaults to lowercase when nil
	CleanText               *bool               // defaults to true
	HandleChineseChars      *bool               // defaults to true
	MaxCharsPerWord         int                 // <= 0 defaults to 100 (or tokenizer.json setting)
	AccentStripper          func(string) string // optional override (default: stripAccentsStd)
}

// WordPiece implements pure-Go BERT WordPiece token counting and greedy longest-match
// encoding. It is immutable after construction and safe for concurrent use.
type WordPiece struct {
	vocab           map[string]int32
	unkToken        string
	unkID           int32
	continuing      string
	lowercase       bool
	stripAccents    bool
	cleanText       bool
	handleChinese   bool
	maxCharsPerWord int
	accentStripper  func(string) string

	nameOnce sync.Once
	names    map[int32]string
}

// NewWordPiece loads a BERT WordPiece vocabulary from cfg.Source.
// Both plain-text `vocab.txt` (one token per line) and HuggingFace `tokenizer.json`
// (`model.type == "WordPiece"`) are supported.
func NewWordPiece(cfg WordPieceConfig) (*WordPiece, error) {
	raw, err := asset.ReadAll(cfg.Source.Data, cfg.Source.Size, cfg.MaxBytes)
	if err != nil {
		return nil, fmt.Errorf("yuwen/count: loading wordpiece vocab: %w", err)
	}
	if err := asset.VerifySHA1Hex(raw, cfg.ExpectedSHA1); err != nil {
		return nil, fmt.Errorf("yuwen/count: verifying wordpiece vocab: %w", err)
	}

	unkToken := cfg.UnkToken
	continuing := cfg.ContinuingSubwordPrefix
	maxChars := cfg.MaxCharsPerWord

	lowercase := true
	cleanText := true
	handleChinese := true
	hasLower := false
	var stripAccentsPtr *bool

	var vocab map[string]int32
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) > 0 && trimmed[0] == '{' {
		var parsed struct {
			Normalizer *struct {
				Type               string `json:"type"`
				CleanText          *bool  `json:"clean_text"`
				HandleChineseChars *bool  `json:"handle_chinese_chars"`
				StripAccents       *bool  `json:"strip_accents"`
				Lowercase          *bool  `json:"lowercase"`
			} `json:"normalizer"`
			Model struct {
				Type                    string           `json:"type"`
				Vocab                   map[string]int32 `json:"vocab"`
				UnkToken                string           `json:"unk_token"`
				ContinuingSubwordPrefix string           `json:"continuing_subword_prefix"`
				MaxInputCharsPerWord    int              `json:"max_input_chars_per_word"`
			} `json:"model"`
		}
		if err := json.Unmarshal(trimmed, &parsed); err != nil {
			return nil, fmt.Errorf("%w: parsing wordpiece tokenizer.json: %v", ErrInvalidFormat, err)
		}
		if !strings.EqualFold(parsed.Model.Type, "WordPiece") {
			return nil, fmt.Errorf("%w: tokenizer.json declares model type %q, want WordPiece", ErrUnsupportedModel, parsed.Model.Type)
		}
		vocab = parsed.Model.Vocab
		if unkToken == "" && parsed.Model.UnkToken != "" {
			unkToken = parsed.Model.UnkToken
		}
		if continuing == "" && parsed.Model.ContinuingSubwordPrefix != "" {
			continuing = parsed.Model.ContinuingSubwordPrefix
		}
		if maxChars <= 0 && parsed.Model.MaxInputCharsPerWord > 0 {
			maxChars = parsed.Model.MaxInputCharsPerWord
		}
		if parsed.Normalizer != nil {
			if parsed.Normalizer.CleanText != nil {
				cleanText = *parsed.Normalizer.CleanText
			}
			if parsed.Normalizer.HandleChineseChars != nil {
				handleChinese = *parsed.Normalizer.HandleChineseChars
			}
			if parsed.Normalizer.Lowercase != nil {
				lowercase = *parsed.Normalizer.Lowercase
				hasLower = true
			}
			if parsed.Normalizer.StripAccents != nil {
				v := *parsed.Normalizer.StripAccents
				stripAccentsPtr = &v
			}
		}
	} else {
		vocab, err = parseWordPieceVocab(raw)
		if err != nil {
			return nil, err
		}
	}

	if len(vocab) == 0 {
		return nil, ErrEmptyVocab
	}
	if unkToken == "" {
		unkToken = "[UNK]"
	}
	unkID, ok := vocab[unkToken]
	if !ok {
		return nil, fmt.Errorf("%w: %q", ErrMissingUnkToken, unkToken)
	}
	if continuing == "" {
		continuing = "##"
	}
	if maxChars <= 0 {
		maxChars = defaultWordPieceMaxCharsPerWord
	}
	if cfg.CleanText != nil {
		cleanText = *cfg.CleanText
	}
	if cfg.HandleChineseChars != nil {
		handleChinese = *cfg.HandleChineseChars
	}
	if cfg.Lowercase != nil {
		lowercase = *cfg.Lowercase
		hasLower = true
	}
	_ = hasLower
	stripAccents := lowercase
	if stripAccentsPtr != nil {
		stripAccents = *stripAccentsPtr
	}
	if cfg.StripAccents != nil {
		stripAccents = *cfg.StripAccents
	}
	accentFn := cfg.AccentStripper
	if accentFn == nil {
		accentFn = stripAccentsStd
	}

	return &WordPiece{
		vocab:           vocab,
		unkToken:        unkToken,
		unkID:           unkID,
		continuing:      continuing,
		lowercase:       lowercase,
		stripAccents:    stripAccents,
		cleanText:       cleanText,
		handleChinese:   handleChinese,
		maxCharsPerWord: maxChars,
		accentStripper:  accentFn,
	}, nil
}

func parseWordPieceVocab(raw []byte) (map[string]int32, error) {
	lines := strings.Split(strings.ReplaceAll(string(raw), "\r\n", "\n"), "\n")
	vocab := make(map[string]int32, len(lines))
	for i, line := range lines {
		if line == "" && i == len(lines)-1 {
			continue
		}
		token := strings.TrimSuffix(line, "\r")
		if _, dup := vocab[token]; dup {
			continue
		}
		vocab[token] = int32(i)
	}
	if len(vocab) == 0 {
		return nil, ErrEmptyVocab
	}
	return vocab, nil
}

// Count returns the number of WordPiece tokens occupied by text.
func (m *WordPiece) Count(text string) int {
	if m == nil || text == "" {
		return 0
	}
	n, _ := m.encode(text, false)
	return n
}

// TrimToLimit returns the longest rune prefix of text with Count(prefix) <= limit.
func (m *WordPiece) TrimToLimit(text string, limit int) string {
	return trimToRuneLimitByCount(text, limit, m.Count)
}

// Encode returns the WordPiece vocabulary IDs for text.
func (m *WordPiece) Encode(text string) []int32 {
	if m == nil || text == "" {
		return nil
	}
	_, ids := m.encode(text, true)
	return ids
}

// Tokens returns the WordPiece token strings (including "##" continuations and unkToken).
func (m *WordPiece) Tokens(text string) []string {
	ids := m.Encode(text)
	if len(ids) == 0 {
		return nil
	}
	m.nameOnce.Do(func() {
		m.names = make(map[int32]string, len(m.vocab))
		for piece, id := range m.vocab {
			m.names[id] = piece
		}
	})
	names := make([]string, len(ids))
	for i, id := range ids {
		names[i] = m.names[id]
	}
	return names
}

func (m *WordPiece) normalize(text string) string {
	s := text
	if m.cleanText {
		s = cleanBertText(s)
	}
	if m.handleChinese {
		s = padChineseChars(s)
	}
	if m.lowercase {
		s = strings.ToLower(s)
	}
	if m.stripAccents {
		s = m.accentStripper(s)
	}
	return s
}

func (m *WordPiece) encode(text string, wantIDs bool) (int, []int32) {
	s := m.normalize(text)
	if strings.TrimSpace(s) == "" {
		return 0, nil
	}
	total := 0
	var ids []int32
	appendID := func(id int32) {
		total++
		if wantIDs {
			ids = append(ids, id)
		}
	}
	var pieces []int32
	for _, word := range preTokenizeBert(s) {
		if word == "" {
			continue
		}
		runes := []rune(word)
		if len(runes) > m.maxCharsPerWord {
			appendID(m.unkID)
			continue
		}
		pieces = pieces[:0]
		start := 0
		bad := false
		for start < len(runes) {
			end := len(runes)
			matched := false
			for end > start {
				piece := string(runes[start:end])
				if start > 0 {
					piece = m.continuing + piece
				}
				if id, ok := m.vocab[piece]; ok {
					pieces = append(pieces, id)
					start = end
					matched = true
					break
				}
				end--
			}
			if !matched {
				bad = true
				break
			}
		}
		if bad {
			appendID(m.unkID)
			continue
		}
		for _, id := range pieces {
			appendID(id)
		}
	}
	return total, ids
}

func cleanBertText(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	for _, r := range s {
		switch {
		case r == 0 || r == 0xFFFD:
			continue
		case unicode.IsSpace(r):
			b.WriteByte(' ')
		case unicode.IsControl(r) || unicode.In(r, unicode.Cf):
			continue
		default:
			b.WriteRune(r)
		}
	}
	return b.String()
}

func padChineseChars(s string) string {
	var b strings.Builder
	b.Grow(len(s) + 8)
	prevSpace := true
	for _, r := range s {
		if isBertChineseChar(r) {
			if !prevSpace {
				b.WriteByte(' ')
			}
			b.WriteRune(r)
			b.WriteByte(' ')
			prevSpace = true
			continue
		}
		prevSpace = r == ' '
		b.WriteRune(r)
	}
	return b.String()
}

func isBertChineseChar(r rune) bool {
	return (r >= 0x4E00 && r <= 0x9FFF) ||
		(r >= 0x3400 && r <= 0x4DBF) ||
		(r >= 0x20000 && r <= 0x2A6DF) ||
		(r >= 0x2A700 && r <= 0x2B73F) ||
		(r >= 0x2B740 && r <= 0x2B81F) ||
		(r >= 0x2B820 && r <= 0x2CEAF) ||
		(r >= 0xF900 && r <= 0xFAFF) ||
		(r >= 0x2F800 && r <= 0x2FA1F)
}

func preTokenizeBert(s string) []string {
	var out []string
	var cur strings.Builder
	flush := func() {
		if cur.Len() > 0 {
			out = append(out, cur.String())
			cur.Reset()
		}
	}
	for _, r := range s {
		switch {
		case unicode.IsSpace(r):
			flush()
		case isBertPunctuation(r):
			flush()
			out = append(out, string(r))
		case isBertChineseChar(r):
			flush()
			out = append(out, string(r))
		default:
			cur.WriteRune(r)
		}
	}
	flush()
	return out
}

func isBertPunctuation(r rune) bool {
	if (r >= 33 && r <= 47) || (r >= 58 && r <= 64) || (r >= 91 && r <= 96) || (r >= 123 && r <= 126) {
		return true
	}
	return unicode.IsPunct(r)
}
