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

package count

import (
	"container/heap"
	"encoding/base64"
	"fmt"
	"math"
	"strconv"
	"strings"
	"sync"
	"unicode"

	"github.com/SummerTea/yuwen/internal/asset"
)

// TiktokenEncoding selects the pre-tokenization ruleset for Tiktoken.
type TiktokenEncoding string

const (
	// TiktokenCL100K selects OpenAI cl100k_base pre-tokenization.
	TiktokenCL100K TiktokenEncoding = "cl100k_base"
	// TiktokenO200K selects OpenAI o200k_base pre-tokenization.
	TiktokenO200K TiktokenEncoding = "o200k_base"
	// TiktokenR50K selects OpenAI r50k_base / p50k_base / gpt2 pre-tokenization.
	TiktokenR50K TiktokenEncoding = "r50k_base"
)

const tiktokenMemoLimit = 8192

// TiktokenConfig configures a pure-Go tiktoken BPE counter/encoder.
type TiktokenConfig struct {
	Source       Source
	Encoding     TiktokenEncoding // defaults to TiktokenCL100K when empty
	ExpectedSHA1 string
	MaxBytes     int64 // <= 0 uses asset.DefaultMaxBytes
}

// Tiktoken implements exact pure-Go tiktoken BPE counting, encoding, and decoding.
// It is immutable after construction and safe for concurrent use.
type Tiktoken struct {
	encoding TiktokenEncoding
	ranks    map[string]int32

	nameOnce sync.Once
	byID     map[int32]string

	mu   sync.Mutex
	memo map[string]int
}

// NewTiktoken loads a tiktoken `.tiktoken` rank table from cfg.Source.
func NewTiktoken(cfg TiktokenConfig) (*Tiktoken, error) {
	enc := cfg.Encoding
	if enc == "" {
		enc = TiktokenCL100K
	}
	switch enc {
	case TiktokenCL100K, TiktokenO200K, TiktokenR50K:
	default:
		return nil, fmt.Errorf("%w: unknown tiktoken encoding %q", ErrUnsupportedModel, cfg.Encoding)
	}
	raw, err := asset.ReadAll(cfg.Source.Data, cfg.Source.Size, cfg.MaxBytes)
	if err != nil {
		return nil, fmt.Errorf("yuwen/count: loading tiktoken table: %w", err)
	}
	if err := asset.VerifySHA1Hex(raw, cfg.ExpectedSHA1); err != nil {
		return nil, fmt.Errorf("yuwen/count: verifying tiktoken table: %w", err)
	}
	ranks, err := parseTiktokenTable(raw)
	if err != nil {
		return nil, err
	}
	return &Tiktoken{
		encoding: enc,
		ranks:    ranks,
		memo:     make(map[string]int, 256),
	}, nil
}

func parseTiktokenTable(raw []byte) (map[string]int32, error) {
	text := string(raw)
	lines := strings.Split(text, "\n")
	ranks := make(map[string]int32, len(lines))
	for i, line := range lines {
		line = strings.TrimRight(line, "\r")
		if line == "" {
			continue
		}
		tokB64, rankStr, ok := strings.Cut(line, " ")
		if !ok || tokB64 == "" || rankStr == "" {
			return nil, fmt.Errorf("%w: tiktoken line %d expected \"<base64> <rank>\"", ErrInvalidFormat, i+1)
		}
		decoded, err := base64.StdEncoding.DecodeString(tokB64)
		if err != nil {
			return nil, fmt.Errorf("%w: tiktoken line %d invalid base64: %v", ErrInvalidFormat, i+1, err)
		}
		rankVal, err := strconv.Atoi(rankStr)
		if err != nil || rankVal < 0 || rankVal > math.MaxInt32 {
			return nil, fmt.Errorf("%w: tiktoken line %d invalid rank %q", ErrInvalidFormat, i+1, rankStr)
		}
		ranks[string(decoded)] = int32(rankVal)
	}
	if len(ranks) == 0 {
		return nil, ErrEmptyVocab
	}
	return ranks, nil
}

// Count returns the exact number of BPE tokens occupied by text.
func (t *Tiktoken) Count(text string) int {
	if t == nil || text == "" {
		return 0
	}
	total := 0
	for _, piece := range t.pretokenize(text) {
		if id, ok := t.ranks[piece]; ok {
			_ = id
			total++
			continue
		}
		if cached, ok := t.memoGet(piece); ok {
			total += cached
			continue
		}
		n := len(t.bytePairMergeIDs(piece))
		t.memoPut(piece, n)
		total += n
	}
	return total
}

// TrimToLimit returns the longest rune prefix of text with Count(prefix) <= limit.
func (t *Tiktoken) TrimToLimit(text string, limit int) string {
	return trimToRuneLimitByCount(text, limit, t.Count)
}

// Encode encodes text into exact tiktoken token IDs.
func (t *Tiktoken) Encode(text string) []int32 {
	if t == nil || text == "" {
		return nil
	}
	var ids []int32
	for _, piece := range t.pretokenize(text) {
		if id, ok := t.ranks[piece]; ok {
			ids = append(ids, id)
			continue
		}
		ids = append(ids, t.bytePairMergeIDs(piece)...)
	}
	return ids
}

// Tokens returns the raw token byte strings corresponding to Encode(text).
func (t *Tiktoken) Tokens(text string) []string {
	ids := t.Encode(text)
	if len(ids) == 0 {
		return nil
	}
	t.ensureReverseTable()
	out := make([]string, len(ids))
	for i, id := range ids {
		out[i] = t.byID[id]
	}
	return out
}

// Decode converts token IDs back into text (unknown IDs are skipped).
func (t *Tiktoken) Decode(ids []int32) string {
	if t == nil || len(ids) == 0 {
		return ""
	}
	t.ensureReverseTable()
	var b strings.Builder
	for _, id := range ids {
		if s, ok := t.byID[id]; ok {
			b.WriteString(s)
		}
	}
	return b.String()
}

func (t *Tiktoken) ensureReverseTable() {
	t.nameOnce.Do(func() {
		m := make(map[int32]string, len(t.ranks))
		for k, id := range t.ranks {
			m[id] = k
		}
		t.byID = m
	})
}

func (t *Tiktoken) memoGet(piece string) (int, bool) {
	t.mu.Lock()
	defer t.mu.Unlock()
	v, ok := t.memo[piece]
	return v, ok
}

func (t *Tiktoken) memoPut(piece string, n int) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if len(t.memo) >= tiktokenMemoLimit {
		t.memo = make(map[string]int, tiktokenMemoLimit)
	}
	t.memo[piece] = n
}

func (t *Tiktoken) pretokenize(text string) []string {
	switch t.encoding {
	case TiktokenO200K:
		return pretokenizeO200K(text)
	case TiktokenR50K:
		return pretokenizeR50K(text)
	default:
		return pretokenizeCL100K(text)
	}
}

func (t *Tiktoken) bytePairMergeIDs(piece string) []int32 {
	n := len(piece)
	if n == 0 {
		return nil
	}
	if n == 1 {
		if id, ok := t.ranks[piece]; ok {
			return []int32{id}
		}
		return []int32{-1}
	}
	if n <= 64 {
		return t.bytePairMergeSmall(piece)
	}
	return t.bytePairMergeHeap(piece)
}

func (t *Tiktoken) bytePairMergeSmall(piece string) []int32 {
	n := len(piece)
	type bpePart struct {
		start int
		rank  int32
	}
	parts := make([]bpePart, n+1)
	for i := 0; i <= n; i++ {
		parts[i] = bpePart{start: i, rank: math.MaxInt32}
	}
	getRank := func(idx int) int32 {
		if idx+2 >= len(parts) {
			return math.MaxInt32
		}
		if r, ok := t.ranks[piece[parts[idx].start:parts[idx+2].start]]; ok {
			return r
		}
		return math.MaxInt32
	}
	for i := 0; i+2 < len(parts); i++ {
		parts[i].rank = getRank(i)
	}

	for len(parts) > 2 {
		minRank := int32(math.MaxInt32)
		minIdx := -1
		for i := 0; i < len(parts)-1; i++ {
			if parts[i].rank < minRank {
				minRank = parts[i].rank
				minIdx = i
			}
		}
		if minIdx < 0 || minRank == math.MaxInt32 {
			break
		}
		parts[minIdx].rank = math.MaxInt32
		if minIdx+2 < len(parts) {
			copy(parts[minIdx+1:], parts[minIdx+2:])
			parts = parts[:len(parts)-1]
		}
		parts[minIdx].rank = getRank(minIdx)
		if minIdx > 0 {
			parts[minIdx-1].rank = getRank(minIdx - 1)
		}
	}

	out := make([]int32, len(parts)-1)
	for i := 0; i < len(parts)-1; i++ {
		sub := piece[parts[i].start:parts[i+1].start]
		if id, ok := t.ranks[sub]; ok {
			out[i] = id
		} else {
			out[i] = -1
		}
	}
	return out
}

type tiktokenHeapEntry struct {
	rank int32
	left int
	ver  int32
}

type tiktokenHeap []tiktokenHeapEntry

func (h tiktokenHeap) Len() int { return len(h) }
func (h tiktokenHeap) Less(i, j int) bool {
	if h[i].rank != h[j].rank {
		return h[i].rank < h[j].rank
	}
	return h[i].left < h[j].left
}
func (h tiktokenHeap) Swap(i, j int)       { h[i], h[j] = h[j], h[i] }
func (h *tiktokenHeap) Push(x any)        { *h = append(*h, x.(tiktokenHeapEntry)) }
func (h *tiktokenHeap) Pop() any          { old := *h; x := old[len(old)-1]; *h = old[:len(old)-1]; return x }

func (t *Tiktoken) bytePairMergeHeap(piece string) []int32 {
	n := len(piece)
	endPos := make([]int, n)
	prev := make([]int, n)
	next := make([]int, n)
	alive := make([]bool, n)
	ver := make([]int32, n)
	for i := 0; i < n; i++ {
		endPos[i] = i + 1
		prev[i] = i - 1
		next[i] = i + 1
		alive[i] = true
	}
	next[n-1] = -1

	h := make(tiktokenHeap, 0, n)
	pushPair := func(left int) {
		if left < 0 || !alive[left] {
			return
		}
		right := next[left]
		if right < 0 || !alive[right] {
			return
		}
		if r, ok := t.ranks[piece[left:endPos[right]]]; ok {
			heap.Push(&h, tiktokenHeapEntry{rank: r, left: left, ver: ver[left]})
		}
	}
	for i := 0; i < n-1; i++ {
		pushPair(i)
	}
	heap.Init(&h)

	for h.Len() > 0 {
		e := heap.Pop(&h).(tiktokenHeapEntry)
		if !alive[e.left] || ver[e.left] != e.ver {
			continue
		}
		right := next[e.left]
		if right < 0 || !alive[right] {
			continue
		}
		// Verify current rank matches because right could have changed.
		r, ok := t.ranks[piece[e.left:endPos[right]]]
		if !ok || r != e.rank {
			continue
		}

		// Merge right into e.left.
		endPos[e.left] = endPos[right]
		ver[e.left]++
		alive[right] = false
		rn := next[right]
		next[e.left] = rn
		if rn >= 0 {
			prev[rn] = e.left
		}
		if prev[e.left] >= 0 {
			ver[prev[e.left]]++
			pushPair(prev[e.left])
		}
		pushPair(e.left)
	}

	var out []int32
	for cur := 0; cur >= 0; cur = next[cur] {
		sub := piece[cur:endPos[cur]]
		if id, ok := t.ranks[sub]; ok {
			out = append(out, id)
		} else {
			out = append(out, -1)
		}
	}
	return out
}

// ---------------------------------------------------------------------------
// Pre-tokenizers matching cl100k_base, o200k_base, r50k_base
// ---------------------------------------------------------------------------

func pretokenizeCL100K(s string) []string {
	if s == "" {
		return nil
	}
	rs := []rune(s)
	n := len(rs)
	out := make([]string, 0, n/4+1)
	for i := 0; i < n; {
		next := matchCL100K(rs, i)
		out = append(out, string(rs[i:next]))
		i = next
	}
	return out
}

func matchCL100K(rs []rune, i int) int {
	n := len(rs)
	// 1. '(?i:[sdmt]|ll|ve|re)
	if next, ok := matchCL100KContraction(rs, i); ok {
		return next
	}
	// 2. [^\r\n\p{L}\p{N}]?+\p{L}++
	{
		start := i
		if rs[start] != '\r' && rs[start] != '\n' && !unicode.IsLetter(rs[start]) && !unicode.IsNumber(rs[start]) {
			start++
		}
		if start < n && unicode.IsLetter(rs[start]) {
			end := start + 1
			for end < n && unicode.IsLetter(rs[end]) {
				end++
			}
			return end
		}
	}
	// 3. \p{N}{1,3}+
	if unicode.IsNumber(rs[i]) {
		end := i + 1
		for end < n && end-i < 3 && unicode.IsNumber(rs[end]) {
			end++
		}
		return end
	}
	// 4. " ?[^\s\p{L}\p{N}]++[\r\n]*+"
	{
		start := i
		if rs[start] == ' ' {
			start++
		}
		if start < n && !unicode.IsSpace(rs[start]) && !unicode.IsLetter(rs[start]) && !unicode.IsNumber(rs[start]) {
			end := start + 1
			for end < n && !unicode.IsSpace(rs[end]) && !unicode.IsLetter(rs[end]) && !unicode.IsNumber(rs[end]) {
				end++
			}
			for end < n && (rs[end] == '\r' || rs[end] == '\n') {
				end++
			}
			return end
		}
	}
	// 5. \s++$
	{
		end := i
		for end < n && unicode.IsSpace(rs[end]) {
			end++
		}
		if end > i && end == n {
			return end
		}
	}
	// 6. \s*[\r\n]
	{
		end := i
		for end < n && unicode.IsSpace(rs[end]) {
			end++
		}
		lastNL := -1
		for k := i; k < end; k++ {
			if rs[k] == '\r' || rs[k] == '\n' {
				lastNL = k
			}
		}
		if lastNL >= 0 {
			return lastNL + 1
		}
	}
	// 7. \s+(?!\S)
	{
		end := i
		for end < n && unicode.IsSpace(rs[end]) {
			end++
		}
		if end-i >= 2 && end < n && !unicode.IsSpace(rs[end]) {
			return end - 1
		}
	}
	// 8. \s (and safety fallback)
	return i + 1
}

func matchCL100KContraction(rs []rune, i int) (int, bool) {
	if i >= len(rs) || rs[i] != '\'' {
		return i, false
	}
	if i+2 < len(rs) {
		a := unicode.ToLower(rs[i+1])
		b := unicode.ToLower(rs[i+2])
		if (a == 'l' && b == 'l') || (a == 'v' && b == 'e') || (a == 'r' && b == 'e') {
			return i + 3, true
		}
	}
	if i+1 < len(rs) {
		switch unicode.ToLower(rs[i+1]) {
		case 's', 'd', 'm', 't':
			return i + 2, true
		}
	}
	return i, false
}

func pretokenizeO200K(s string) []string {
	if s == "" {
		return nil
	}
	rs := []rune(s)
	n := len(rs)
	out := make([]string, 0, n/4+1)
	for i := 0; i < n; {
		next := matchO200K(rs, i)
		out = append(out, string(rs[i:next]))
		i = next
	}
	return out
}

func isO200KUpper(r rune) bool {
	return unicode.In(r, unicode.Lu, unicode.Lt, unicode.Lm, unicode.Lo, unicode.M)
}

func isO200KLower(r rune) bool {
	return unicode.In(r, unicode.Ll, unicode.Lm, unicode.Lo, unicode.M)
}

func matchO200KContractionEnd(rs []rune, pos int) int {
	for _, suf := range []string{"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"} {
		sr := []rune(suf)
		if pos+len(sr) <= len(rs) {
			ok := true
			for k := range sr {
				if unicode.ToLower(rs[pos+k]) != unicode.ToLower(sr[k]) {
					ok = false
					break
				}
			}
			if ok {
				return pos + len(sr)
			}
		}
	}
	return pos
}

func matchO200K(rs []rune, i int) int {
	n := len(rs)
	// Branch 1: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
	if next, ok := matchO200KWord(rs, i, false); ok {
		return next
	}
	// Branch 2: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
	if next, ok := matchO200KWord(rs, i, true); ok {
		return next
	}
	// Branch 3: \p{N}{1,3}
	if unicode.IsNumber(rs[i]) {
		end := i + 1
		for end < n && end-i < 3 && unicode.IsNumber(rs[end]) {
			end++
		}
		return end
	}
	// Branch 4: " ?[^\s\p{L}\p{N}]+[\r\n/]*"
	{
		start := i
		if rs[start] == ' ' {
			start++
		}
		if start < n && !unicode.IsSpace(rs[start]) && !unicode.IsLetter(rs[start]) && !unicode.IsNumber(rs[start]) {
			end := start + 1
			for end < n && !unicode.IsSpace(rs[end]) && !unicode.IsLetter(rs[end]) && !unicode.IsNumber(rs[end]) {
				end++
			}
			for end < n && (rs[end] == '\r' || rs[end] == '\n' || rs[end] == '/') {
				end++
			}
			return end
		}
	}
	// Branch 5: \s*[\r\n]+
	{
		end := i
		for end < n && unicode.IsSpace(rs[end]) {
			end++
		}
		lastNL := -1
		for k := i; k < end; k++ {
			if rs[k] == '\r' || rs[k] == '\n' {
				lastNL = k
			}
		}
		if lastNL >= 0 {
			return lastNL + 1
		}
	}
	// Branch 6: \s+(?!\S)
	// Branch 7: \s+
	{
		end := i
		for end < n && unicode.IsSpace(rs[end]) {
			end++
		}
		if end > i {
			if end-i >= 2 && end < n && !unicode.IsSpace(rs[end]) {
				return end - 1
			}
			return end
		}
	}
	return i + 1
}

func matchO200KWord(rs []rune, i int, upperReq bool) (int, bool) {
	n := len(rs)
	// Try optional prefix first if allowed, then backtrack to no prefix if body fails.
	attempts := 1
	starts := [2]int{i, i}
	if rs[i] != '\r' && rs[i] != '\n' && !unicode.IsLetter(rs[i]) && !unicode.IsNumber(rs[i]) {
		starts[0] = i + 1
		starts[1] = i
		attempts = 2
	}
	for a := 0; a < attempts; a++ {
		p := starts[a]
		if p >= n {
			continue
		}
		uEnd := p
		for uEnd < n && isO200KUpper(rs[uEnd]) {
			uEnd++
		}
		if !upperReq {
			// U* L+
			if uEnd < n && isO200KLower(rs[uEnd]) {
				lEnd := uEnd + 1
				for lEnd < n && isO200KLower(rs[lEnd]) {
					lEnd++
				}
				return matchO200KContractionEnd(rs, lEnd), true
			}
			// Backtrack U* so last character is in L (handles Lm/Lo/M like "中A" -> "中"):
			// if k is the rightmost index in [p, uEnd) with isO200KLower(rs[k]),
			// then every rune in (k, uEnd) is not lower, so L+ ends at k+1.
			for k := uEnd - 1; k >= p; k-- {
				if isO200KLower(rs[k]) {
					return matchO200KContractionEnd(rs, k+1), true
				}
			}
		} else {
			// U+ L*
			if uEnd > p {
				lEnd := uEnd
				for lEnd < n && isO200KLower(rs[lEnd]) {
					lEnd++
				}
				return matchO200KContractionEnd(rs, lEnd), true
			}
		}
	}
	return i, false
}

func pretokenizeR50K(s string) []string {
	if s == "" {
		return nil
	}
	rs := []rune(s)
	n := len(rs)
	out := make([]string, 0, n/4+1)
	for i := 0; i < n; {
		next := matchR50K(rs, i)
		out = append(out, string(rs[i:next]))
		i = next
	}
	return out
}

func matchR50K(rs []rune, i int) int {
	n := len(rs)
	// 1. '(?:[sdmt]|ll|ve|re) (case-sensitive in original r50k/gpt2)
	if rs[i] == '\'' {
		if i+2 < n {
			a, b := rs[i+1], rs[i+2]
			if (a == 'l' && b == 'l') || (a == 'v' && b == 'e') || (a == 'r' && b == 'e') {
				return i + 3
			}
		}
		if i+1 < n {
			switch rs[i+1] {
			case 's', 'd', 'm', 't':
				return i + 2
			}
		}
	}
	// 2. " ?\p{L}++"
	{
		start := i
		if rs[start] == ' ' {
			start++
		}
		if start < n && unicode.IsLetter(rs[start]) {
			end := start + 1
			for end < n && unicode.IsLetter(rs[end]) {
				end++
			}
			return end
		}
	}
	// 3. " ?\p{N}++"
	{
		start := i
		if rs[start] == ' ' {
			start++
		}
		if start < n && unicode.IsNumber(rs[start]) {
			end := start + 1
			for end < n && unicode.IsNumber(rs[end]) {
				end++
			}
			return end
		}
	}
	// 4. " ?[^\s\p{L}\p{N}]++"
	{
		start := i
		if rs[start] == ' ' {
			start++
		}
		if start < n && !unicode.IsSpace(rs[start]) && !unicode.IsLetter(rs[start]) && !unicode.IsNumber(rs[start]) {
			end := start + 1
			for end < n && !unicode.IsSpace(rs[end]) && !unicode.IsLetter(rs[end]) && !unicode.IsNumber(rs[end]) {
				end++
			}
			return end
		}
	}
	// 5. \s++$
	{
		end := i
		for end < n && unicode.IsSpace(rs[end]) {
			end++
		}
		if end > i && end == n {
			return end
		}
	}
	// 6. \s+(?!\S)
	{
		end := i
		for end < n && unicode.IsSpace(rs[end]) {
			end++
		}
		if end-i >= 2 && end < n && !unicode.IsSpace(rs[end]) {
			return end - 1
		}
	}
	// 7. \s
	return i + 1
}
