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
//  RAGFlow internal/tokenizer/bpe.go: pure-Go standard library NFC normalizer,
//  io.ReaderAt Source loading, and public Encoder API.

package count

import (
	"container/heap"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"

	"github.com/SummerTea/yuwen/internal/asset"
)

// BPEFlavor selects text normalization and pre-tokenization rules for HuggingFace
// tokenizer.json BPE models.
type BPEFlavor uint8

const (
	// BPEFlavorQwen is byte-level BPE (Qwen2/Qwen3): NFC, regex split, GPT-2 byte alphabet.
	BPEFlavorQwen BPEFlavor = iota
	// BPEFlavorLlama is SentencePiece-BPE (Llama/Mistral/e5-mistral): prepend+replace "▁",
	// merge whole text, <0xXX> byte fallback.
	BPEFlavorLlama
	// BPEFlavorMetaspace is Metaspace-split BPE (mmBERT): Replace " " -> "▁", prepend "▁"
	// per non-newline run, standalone "\n" runs, <0xXX> byte fallback.
	BPEFlavorMetaspace
)

const bpeMergeCacheLimit = 8192

// BPEConfig configures NewBPE for a HuggingFace tokenizer.json BPE asset.
type BPEConfig struct {
	Source       Source
	Flavor       BPEFlavor
	ExpectedSHA1 string
	MaxBytes     int64
	Normalizer   func(string) string // optional override (e.g. external NFC for BPEFlavorQwen)
}

// BPE implements pure-Go HuggingFace tokenizer.json BPE token counting and encoding.
// It is immutable after construction and safe for concurrent use.
type BPE struct {
	vocab        map[string]int32
	merges       map[string]int
	unk          string
	byteFallback bool
	byteLevel    bool
	flavor       BPEFlavor
	qwenNorm     func(string) string

	mu   sync.Mutex
	memo map[string]int

	nameOnce sync.Once
	names    map[int32]string
}

type hfTokenizerJSON struct {
	Model struct {
		Type         string           `json:"type"`
		Vocab        map[string]int32 `json:"vocab"`
		Merges       json.RawMessage  `json:"merges"`
		UnkToken     *string          `json:"unk_token"`
		ByteFallback bool             `json:"byte_fallback"`
	} `json:"model"`
}

// NewBPE loads a HuggingFace tokenizer.json BPE model from cfg.Source.
func NewBPE(cfg BPEConfig) (*BPE, error) {
	switch cfg.Flavor {
	case BPEFlavorQwen, BPEFlavorLlama, BPEFlavorMetaspace:
	default:
		return nil, fmt.Errorf("%w: unknown BPE flavor %d", ErrInvalidConfig, cfg.Flavor)
	}
	raw, err := asset.ReadAll(cfg.Source.Data, cfg.Source.Size, cfg.MaxBytes)
	if err != nil {
		return nil, fmt.Errorf("yuwen/count: loading BPE tokenizer: %w", err)
	}
	if err := asset.VerifySHA1Hex(raw, cfg.ExpectedSHA1); err != nil {
		return nil, fmt.Errorf("yuwen/count: verifying BPE tokenizer: %w", err)
	}

	var parsed hfTokenizerJSON
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return nil, fmt.Errorf("%w: parsing tokenizer.json: %v", ErrInvalidFormat, err)
	}
	if !strings.EqualFold(parsed.Model.Type, "BPE") {
		return nil, fmt.Errorf("%w: tokenizer.json declares model type %q, want BPE", ErrUnsupportedModel, parsed.Model.Type)
	}
	if len(parsed.Model.Vocab) == 0 {
		return nil, ErrEmptyVocab
	}
	merges, err := parseBPEMerges(parsed.Model.Merges)
	if err != nil {
		return nil, err
	}
	normFn := cfg.Normalizer
	if normFn == nil {
		normFn = normalizeNFCStd
	}
	m := &BPE{
		vocab:        parsed.Model.Vocab,
		merges:       merges,
		byteFallback: parsed.Model.ByteFallback,
		byteLevel:    cfg.Flavor == BPEFlavorQwen,
		flavor:       cfg.Flavor,
		qwenNorm:     normFn,
		memo:         make(map[string]int, 256),
	}
	if parsed.Model.UnkToken != nil {
		m.unk = *parsed.Model.UnkToken
	}
	return m, nil
}

func parseBPEMerges(raw json.RawMessage) (map[string]int, error) {
	if len(raw) == 0 {
		return map[string]int{}, nil
	}
	var asStrings []string
	if err := json.Unmarshal(raw, &asStrings); err == nil {
		out := make(map[string]int, len(asStrings))
		for i, m := range asStrings {
			out[m] = i
		}
		return out, nil
	}
	var asPairs [][]string
	if err := json.Unmarshal(raw, &asPairs); err != nil {
		return nil, fmt.Errorf("%w: unsupported merges format: %v", ErrInvalidFormat, err)
	}
	out := make(map[string]int, len(asPairs))
	for i, pair := range asPairs {
		if len(pair) != 2 {
			return nil, fmt.Errorf("%w: bpe merge %d has %d parts", ErrInvalidFormat, i, len(pair))
		}
		out[pair[0]+" "+pair[1]] = i
	}
	return out, nil
}

// Count returns the number of BPE tokens for text.
func (m *BPE) Count(text string) int {
	if m == nil || text == "" {
		return 0
	}
	normalized := m.normalize(text)
	if normalized == "" {
		return 0
	}
	total := 0
	for _, piece := range m.pretokenize(normalized) {
		total += m.countPiece(piece)
	}
	return total
}

// TrimToLimit returns the longest rune prefix of text with Count(prefix) <= limit.
func (m *BPE) TrimToLimit(text string, limit int) string {
	return trimToRuneLimitByCount(text, limit, m.Count)
}

// Encode encodes text into BPE vocabulary token IDs.
func (m *BPE) Encode(text string) []int32 {
	if m == nil || text == "" {
		return nil
	}
	normalized := m.normalize(text)
	if normalized == "" {
		return nil
	}
	var ids []int32
	for _, piece := range m.pretokenize(normalized) {
		ids = append(ids, m.pieceIDs(piece)...)
	}
	return ids
}

// Tokens returns the vocabulary piece strings corresponding to Encode(text).
func (m *BPE) Tokens(text string) []string {
	ids := m.Encode(text)
	if len(ids) == 0 {
		return nil
	}
	m.nameOnce.Do(func() {
		m.names = make(map[int32]string, len(m.vocab))
		for token, id := range m.vocab {
			m.names[id] = token
		}
	})
	names := make([]string, len(ids))
	for i, id := range ids {
		names[i] = m.names[id]
	}
	return names
}

func (m *BPE) normalize(text string) string {
	if text == "" {
		return ""
	}
	switch m.flavor {
	case BPEFlavorQwen:
		return m.qwenNorm(text)
	case BPEFlavorMetaspace:
		return strings.ReplaceAll(text, " ", "\u2581")
	default:
		return "\u2581" + strings.ReplaceAll(text, " ", "\u2581")
	}
}

func (m *BPE) pretokenize(normalized string) []string {
	switch m.flavor {
	case BPEFlavorQwen:
		return pretokenizeQwen(normalized)
	case BPEFlavorMetaspace:
		return pretokenizeMetaspace(normalized)
	default:
		return []string{normalized}
	}
}

func (m *BPE) initialSymbols(piece string) []string {
	var symbols []string
	if m.byteLevel {
		symbols = make([]string, len(piece))
		for i := 0; i < len(piece); i++ {
			symbols[i] = string(bpeByteToRune[piece[i]])
		}
	} else {
		for _, r := range piece {
			symbols = append(symbols, string(r))
		}
	}
	if len(symbols) > 1 {
		symbols = m.merge(symbols)
	}
	return symbols
}

func (m *BPE) countPiece(piece string) int {
	if piece == "" {
		return 0
	}
	if cached, ok := m.memoGet(piece); ok {
		return cached
	}
	symbols := m.initialSymbols(piece)
	count := 0
	for _, sym := range symbols {
		if _, ok := m.vocab[sym]; ok {
			count++
			continue
		}
		if m.byteFallback && len(sym) > 0 {
			count += len(sym)
			continue
		}
		count++
	}
	m.memoPut(piece, count)
	return count
}

func (m *BPE) pieceIDs(piece string) []int32 {
	if piece == "" {
		return nil
	}
	symbols := m.initialSymbols(piece)
	ids := make([]int32, 0, len(symbols))
	for _, sym := range symbols {
		if id, ok := m.vocab[sym]; ok {
			ids = append(ids, id)
			continue
		}
		if m.byteFallback && len(sym) > 0 {
			if m.byteLevel {
				if r, ok := singleRune(sym); ok {
					if b, ok := bpeRuneToByte[r]; ok {
						ids = append(ids, m.bytePieceID(b))
						continue
					}
				}
				ids = append(ids, m.unkID())
				continue
			}
			for i := 0; i < len(sym); i++ {
				ids = append(ids, m.bytePieceID(sym[i]))
			}
			continue
		}
		ids = append(ids, m.unkID())
	}
	return ids
}

func (m *BPE) bytePieceID(b byte) int32 {
	if id, ok := m.vocab[fmt.Sprintf("<0x%02X>", b)]; ok {
		return id
	}
	return m.unkID()
}

func (m *BPE) unkID() int32 {
	if m.unk != "" {
		if id, ok := m.vocab[m.unk]; ok {
			return id
		}
	}
	return -1
}

func singleRune(s string) (rune, bool) {
	r, size := utf8.DecodeRuneInString(s)
	if size == 0 || size != len(s) {
		return 0, false
	}
	return r, true
}

func (m *BPE) merge(symbols []string) []string {
	n := len(symbols)
	if n < 2 {
		return symbols
	}
	prev := make([]int32, n)
	next := make([]int32, n)
	version := make([]int32, n)
	alive := make([]bool, n)
	for i := 0; i < n; i++ {
		prev[i] = int32(i - 1)
		next[i] = int32(i + 1)
		alive[i] = true
	}
	next[n-1] = -1

	h := make(bpeMergeHeap, 0, n)
	pushPair := func(left int32) {
		if left < 0 {
			return
		}
		right := next[left]
		if right < 0 {
			return
		}
		if rank, ok := m.merges[symbols[left]+" "+symbols[right]]; ok {
			heap.Push(&h, bpeMergeEntry{
				rank:     rank,
				left:     left,
				right:    right,
				leftVer:  version[left],
				rightVer: version[right],
			})
		}
	}
	for i := int32(0); i < int32(n); i++ {
		pushPair(i)
	}
	heap.Init(&h)

	roundRank := -1
	var deferred []bpeMergeEntry
	for h.Len() > 0 || len(deferred) > 0 {
		if h.Len() == 0 {
			for _, d := range deferred {
				heap.Push(&h, d)
			}
			deferred = deferred[:0]
			roundRank = -1
		}
		entry := heap.Pop(&h).(bpeMergeEntry)
		if !alive[entry.left] || !alive[entry.right] ||
			version[entry.left] != entry.leftVer || version[entry.right] != entry.rightVer ||
			next[entry.left] != entry.right {
			continue
		}
		if roundRank >= 0 {
			if entry.rank > roundRank {
				heap.Push(&h, entry)
				for _, d := range deferred {
					heap.Push(&h, d)
				}
				deferred = deferred[:0]
				roundRank = -1
				continue
			}
			if entry.rank < roundRank {
				deferred = append(deferred, entry)
				continue
			}
		}
		roundRank = entry.rank

		symbols[entry.left] += symbols[entry.right]
		version[entry.left]++
		alive[entry.right] = false
		rightNext := next[entry.right]
		next[entry.left] = rightNext
		if rightNext >= 0 {
			prev[rightNext] = entry.left
		}
		pushPair(prev[entry.left])
		pushPair(entry.left)
	}

	out := make([]string, 0, n)
	for i := 0; i < n; i++ {
		if alive[i] && prev[i] < 0 {
			for cur := int32(i); cur >= 0; cur = next[cur] {
				out = append(out, symbols[cur])
			}
			break
		}
	}
	if len(out) == 0 {
		return symbols
	}
	return out
}

type bpeMergeEntry struct {
	rank              int
	left, right       int32
	leftVer, rightVer int32
}

type bpeMergeHeap []bpeMergeEntry

func (h bpeMergeHeap) Len() int { return len(h) }
func (h bpeMergeHeap) Less(i, j int) bool {
	if h[i].rank != h[j].rank {
		return h[i].rank < h[j].rank
	}
	return h[i].left < h[j].left
}
func (h bpeMergeHeap) Swap(i, j int) { h[i], h[j] = h[j], h[i] }
func (h *bpeMergeHeap) Push(x any)   { *h = append(*h, x.(bpeMergeEntry)) }
func (h *bpeMergeHeap) Pop() any {
	old := *h
	n := len(old)
	item := old[n-1]
	*h = old[:n-1]
	return item
}

func (m *BPE) memoGet(piece string) (int, bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	v, ok := m.memo[piece]
	return v, ok
}

func (m *BPE) memoPut(piece string, count int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if len(m.memo) >= bpeMergeCacheLimit {
		m.memo = make(map[string]int, bpeMergeCacheLimit)
	}
	m.memo[piece] = count
}

func pretokenizeMetaspace(s string) []string {
	if s == "" {
		return nil
	}
	units := make([]string, 0, 8)
	for _, segment := range splitNewlineSegments(s) {
		if segment == "" {
			continue
		}
		if segment[0] == '\n' {
			units = append(units, segment)
			continue
		}
		for _, unit := range splitMetaspace(segment) {
			if unit == "" {
				continue
			}
			if !strings.HasPrefix(unit, "\u2581") {
				unit = "\u2581" + unit
			}
			units = append(units, unit)
		}
	}
	return units
}

func splitNewlineSegments(s string) []string {
	var segments []string
	for i := 0; i < len(s); {
		j := i
		for j < len(s) && s[j] == '\n' {
			j++
		}
		if j > i {
			segments = append(segments, s[i:j])
			i = j
			continue
		}
		for j < len(s) && s[j] != '\n' {
			j++
		}
		segments = append(segments, s[i:j])
		i = j
	}
	return segments
}

func splitMetaspace(segment string) []string {
	if !strings.Contains(segment, "\u2581") {
		return []string{segment}
	}
	chunks := strings.Split(segment, "\u2581")
	units := make([]string, 0, len(chunks))
	if chunks[0] != "" {
		units = append(units, chunks[0])
	}
	for _, chunk := range chunks[1:] {
		units = append(units, "\u2581"+chunk)
	}
	return units
}

func pretokenizeQwen(s string) []string {
	var out []string
	rs := []rune(s)
	i := 0
	for i < len(rs) {
		if piece, next, ok := matchQwenAlternative(rs, i); ok && next > i {
			out = append(out, piece)
			i = next
			continue
		}
		out = append(out, string(rs[i]))
		i++
	}
	return out
}

func matchQwenAlternative(rs []rune, i int) (string, int, bool) {
	for _, suffix := range []string{"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"} {
		if hasRunePrefixFold(rs[i:], suffix) {
			return string(rs[i : i+len([]rune(suffix))]), i + len([]rune(suffix)), true
		}
	}
	{
		start := i
		if !unicode.IsLetter(rs[start]) && rs[start] != '\r' && rs[start] != '\n' && !unicode.IsNumber(rs[start]) {
			start++
		}
		if start < len(rs) && unicode.IsLetter(rs[start]) {
			end := start
			for end < len(rs) && unicode.IsLetter(rs[end]) {
				end++
			}
			return string(rs[i:end]), end, true
		}
	}
	if unicode.IsNumber(rs[i]) {
		return string(rs[i]), i + 1, true
	}
	{
		start := i
		if rs[start] == ' ' {
			start++
		}
		if start < len(rs) && !unicode.IsSpace(rs[start]) && !unicode.IsLetter(rs[start]) && !unicode.IsNumber(rs[start]) {
			end := start
			for end < len(rs) && !unicode.IsSpace(rs[end]) && !unicode.IsLetter(rs[end]) && !unicode.IsNumber(rs[end]) {
				end++
			}
			for end < len(rs) && (rs[end] == '\r' || rs[end] == '\n') {
				end++
			}
			return string(rs[i:end]), end, true
		}
	}
	{
		end := i
		for end < len(rs) && unicode.IsSpace(rs[end]) {
			end++
		}
		lastNewline := -1
		for k := i; k < end; k++ {
			if rs[k] == '\r' || rs[k] == '\n' {
				lastNewline = k
			}
		}
		if lastNewline >= 0 {
			return string(rs[i : lastNewline+1]), lastNewline + 1, true
		}
	}
	{
		end := i
		for end < len(rs) && unicode.IsSpace(rs[end]) {
			end++
		}
		if end > i {
			if end-i >= 2 && end < len(rs) && !unicode.IsSpace(rs[end]) {
				return string(rs[i : end-1]), end - 1, true
			}
			return string(rs[i:end]), end, true
		}
	}
	return "", i, false
}

func hasRunePrefixFold(rs []rune, suffix string) bool {
	s := []rune(suffix)
	if len(rs) < len(s) {
		return false
	}
	for i, r := range s {
		if unicode.ToLower(rs[i]) != unicode.ToLower(r) {
			return false
		}
	}
	return true
}

var bpeByteToRune = buildBPEByteToRune()
var bpeRuneToByte = buildBPERuneToByte()

func buildBPERuneToByte() map[rune]byte {
	m := make(map[rune]byte, len(bpeByteToRune))
	for b, r := range bpeByteToRune {
		m[r] = byte(b)
	}
	return m
}

func buildBPEByteToRune() [256]rune {
	var bs, cs []int
	for i := '!'; i <= '~'; i++ {
		bs = append(bs, int(i))
	}
	for i := 0xA1; i <= 0xAC; i++ {
		bs = append(bs, int(i))
	}
	for i := 0xAE; i <= 0xFF; i++ {
		bs = append(bs, int(i))
	}
	cs = append(cs, bs...)
	extra := 0
	for b := 0; b < 256; b++ {
		if slices.Contains(bs, b) {
			continue
		}
		bs = append(bs, b)
		cs = append(cs, 256+extra)
		extra++
	}
	var table [256]rune
	for i := range bs {
		table[bs[i]] = rune(cs[i])
	}
	return table
}
