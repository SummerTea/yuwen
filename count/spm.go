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
//  RAGFlow internal/tokenizer/spm.go: pure-Go stdlib NFKC normalizer, support for
//  both SentencePiece .model protobuf and HuggingFace tokenizer.json Unigram,
//  and caller-injected Source loading.

package count

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strings"
	"unicode"

	"github.com/SummerTea/yuwen/internal/asset"
)

const (
	spmTypeNormal  = 1
	spmTypeUnknown = 2
	spmTypeControl = 3
	spmTypeUser    = 4
	spmTypeUnused  = 5
	spmTypeByte    = 6

	spmPreTokenSpace = '\u2581'
)

// SPMConfig configures NewSentencePiece for a SentencePiece Unigram `.model`
// protobuf file or HuggingFace `tokenizer.json` Unigram model.
type SPMConfig struct {
	Source         Source
	ExpectedSHA1   string
	MaxBytes       int64
	Normalizer     func(string) string // optional override (default: normalizeNFKCStd)
	SplitMetaspace *bool               // defaults to true (HF Metaspace split=true)
}

// SentencePiece implements pure-Go SentencePiece Unigram token counting and
// Viterbi segmentation backed by internal/trie.DoubleArray. It is immutable
// after construction and safe for concurrent use.
type SentencePiece struct {
	pieces         []spmPiece
	vocab          *spmVocab
	normalizer     func(string) string
	splitMetaspace bool
}

type spmPiece struct {
	text  string
	score float32
	typ   int32
}

// NewSentencePiece loads a SentencePiece Unigram model from cfg.Source.
// JSON payloads (leading '{' after whitespace) are parsed as HuggingFace
// tokenizer.json Unigram; all other payloads are parsed as SentencePiece
// ModelProto protobuf binaries.
func NewSentencePiece(cfg SPMConfig) (*SentencePiece, error) {
	raw, err := asset.ReadAll(cfg.Source.Data, cfg.Source.Size, cfg.MaxBytes)
	if err != nil {
		return nil, fmt.Errorf("yuwen/count: loading sentencepiece model: %w", err)
	}
	if err := asset.VerifySHA1Hex(raw, cfg.ExpectedSHA1); err != nil {
		return nil, fmt.Errorf("yuwen/count: verifying sentencepiece model: %w", err)
	}

	splitMeta := true
	if cfg.SplitMetaspace != nil {
		splitMeta = *cfg.SplitMetaspace
	}
	normFn := cfg.Normalizer
	if normFn == nil {
		normFn = normalizeNFKCStd
	}

	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) > 0 && trimmed[0] == '{' {
		return parseSPMTokenizerJSON(trimmed, normFn, splitMeta)
	}
	return parseSPMProtoModel(raw, normFn, splitMeta)
}

func parseSPMTokenizerJSON(raw []byte, normFn func(string) string, splitMeta bool) (*SentencePiece, error) {
	var parsed struct {
		Model struct {
			Type         string            `json:"type"`
			UnkID        *int              `json:"unk_id"`
			ByteFallback bool              `json:"byte_fallback"`
			Vocab        [][]json.RawMessage `json:"vocab"`
		} `json:"model"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return nil, fmt.Errorf("%w: parsing unigram tokenizer.json: %v", ErrInvalidFormat, err)
	}
	if !strings.EqualFold(parsed.Model.Type, "Unigram") {
		return nil, fmt.Errorf("%w: tokenizer.json declares model type %q, want Unigram", ErrUnsupportedModel, parsed.Model.Type)
	}
	if len(parsed.Model.Vocab) == 0 {
		return nil, ErrEmptyVocab
	}

	unkIdx := -1
	if parsed.Model.UnkID != nil {
		unkIdx = *parsed.Model.UnkID
	}

	pieces := make([]spmPiece, 0, len(parsed.Model.Vocab))
	for i, entry := range parsed.Model.Vocab {
		if len(entry) != 2 {
			return nil, fmt.Errorf("%w: unigram vocab entry %d has %d fields", ErrInvalidFormat, i, len(entry))
		}
		var text string
		if err := json.Unmarshal(entry[0], &text); err != nil {
			return nil, fmt.Errorf("%w: unigram vocab entry %d text: %v", ErrInvalidFormat, i, err)
		}
		var score float32
		if err := json.Unmarshal(entry[1], &score); err != nil {
			return nil, fmt.Errorf("%w: unigram vocab entry %d score: %v", ErrInvalidFormat, i, err)
		}
		typ := int32(spmTypeNormal)
		switch {
		case i == unkIdx || text == "<unk>":
			typ = spmTypeUnknown
		case text == "<s>" || text == "</s>" || text == "<pad>" || text == "<mask>":
			typ = spmTypeControl
		case isByteFallbackToken(text):
			typ = spmTypeByte
		}
		pieces = append(pieces, spmPiece{text: text, score: score, typ: typ})
	}
	return buildSentencePiece(pieces, unkIdx, normFn, splitMeta)
}

func parseSPMProtoModel(raw []byte, normFn func(string) string, splitMeta bool) (*SentencePiece, error) {
	var pieces []spmPiece
	modelType := int64(0)

	r := &pbReader{b: raw}
	for {
		field, wire, err := r.readKey()
		if err != nil {
			if errors.Is(err, errPBEOF) {
				break
			}
			return nil, fmt.Errorf("%w: sentencepiece proto: %v", ErrInvalidFormat, err)
		}
		switch {
		case field == 1 && wire == pbWireBytes:
			pieceBytes, err := r.readBytes()
			if err != nil {
				return nil, fmt.Errorf("%w: sentencepiece piece: %v", ErrInvalidFormat, err)
			}
			piece, err := parseSPMPiece(pieceBytes)
			if err != nil {
				return nil, err
			}
			pieces = append(pieces, piece)
		case field == 2 && wire == pbWireBytes:
			spec, err := r.readBytes()
			if err != nil {
				return nil, fmt.Errorf("%w: sentencepiece trainer_spec: %v", ErrInvalidFormat, err)
			}
			sr := &pbReader{b: spec}
			for {
				f, w, err := sr.readKey()
				if err != nil {
					break
				}
				if f == 3 && w == pbWireVarint {
					v, err := sr.readVarint()
					if err != nil {
						break
					}
					modelType = int64(v)
					continue
				}
				if err := sr.skip(w); err != nil {
					break
				}
			}
		case field == 3 && wire == pbWireBytes:
			spec, err := r.readBytes()
			if err != nil {
				return nil, fmt.Errorf("%w: sentencepiece normalizer_spec: %v", ErrInvalidFormat, err)
			}
			if err := validateSPMNormalizerSpec(spec); err != nil {
				return nil, err
			}
		default:
			if err := r.skip(wire); err != nil {
				return nil, fmt.Errorf("%w: sentencepiece proto: %v", ErrInvalidFormat, err)
			}
		}
	}

	if len(pieces) == 0 {
		return nil, ErrEmptyVocab
	}
	if modelType != 1 {
		return nil, fmt.Errorf("%w: sentencepiece model_type %d is not Unigram", ErrUnsupportedModel, modelType)
	}
	return buildSentencePiece(pieces, -1, normFn, splitMeta)
}

func buildSentencePiece(pieces []spmPiece, explicitUnk int, normFn func(string) string, splitMeta bool) (*SentencePiece, error) {
	if len(pieces) == 0 {
		return nil, ErrEmptyVocab
	}
	unkScore := float32(math.MaxFloat32)
	unkID := int32(explicitUnk)
	if unkID >= 0 && int(unkID) < len(pieces) {
		unkScore = pieces[unkID].score
	} else {
		unkID = -1
		for i, p := range pieces {
			if p.typ == spmTypeUnknown {
				unkScore = p.score
				unkID = int32(i)
			}
		}
	}
	if unkScore == math.MaxFloat32 {
		minScore := pieces[0].score
		for _, p := range pieces {
			if p.score < minScore {
				minScore = p.score
			}
		}
		unkScore = minScore - 10
	}

	keys := make([]string, 0, len(pieces))
	ids := make([]int32, 0, len(pieces))
	scores := make([]float32, len(pieces))
	byteByValue := [256]int32{}
	for i := range byteByValue {
		byteByValue[i] = -1
	}
	byteCount := 0
	for i := range pieces {
		p := &pieces[i]
		scores[i] = p.score
		if p.typ == spmTypeControl || p.typ == spmTypeUnknown || p.typ == spmTypeUnused || p.text == "" || strings.IndexByte(p.text, 0) >= 0 {
			continue
		}
		keys = append(keys, p.text)
		ids = append(ids, int32(i))
		if p.typ == spmTypeByte {
			if b, ok := parseByteFallbackToken(p.text); ok {
				if byteByValue[b] < 0 {
					byteCount++
				}
				byteByValue[b] = int32(i)
			}
		}
	}
	byteFallback := byteCount == 256
	vocab, err := newSPMVocab(keys, ids, scores, unkScore, unkID, &byteByValue, byteFallback)
	if err != nil {
		return nil, err
	}
	return &SentencePiece{
		pieces:         pieces,
		vocab:          vocab,
		normalizer:     normFn,
		splitMetaspace: splitMeta,
	}, nil
}

func isByteFallbackToken(s string) bool {
	_, ok := parseByteFallbackToken(s)
	return ok
}

func parseByteFallbackToken(s string) (byte, bool) {
	if len(s) != 6 || s[0] != '<' || s[1] != '0' || s[2] != 'x' || s[5] != '>' {
		return 0, false
	}
	hi, ok1 := fromHex(s[3])
	lo, ok2 := fromHex(s[4])
	if !ok1 || !ok2 {
		return 0, false
	}
	return (hi << 4) | lo, true
}

func fromHex(c byte) (byte, bool) {
	switch {
	case c >= '0' && c <= '9':
		return c - '0', true
	case c >= 'A' && c <= 'F':
		return c - 'A' + 10, true
	case c >= 'a' && c <= 'f':
		return c - 'a' + 10, true
	default:
		return 0, false
	}
}

func parseSPMPiece(raw []byte) (spmPiece, error) {
	piece := spmPiece{typ: spmTypeNormal}
	r := &pbReader{b: raw}
	for {
		field, wire, err := r.readKey()
		if err != nil {
			break
		}
		switch {
		case field == 1 && wire == pbWireBytes:
			b, err := r.readBytes()
			if err != nil {
				return piece, fmt.Errorf("%w: piece text: %v", ErrInvalidFormat, err)
			}
			piece.text = string(b)
		case field == 2 && wire == pbWireFixed32:
			b, err := r.readFixed32()
			if err != nil {
				return piece, fmt.Errorf("%w: piece score: %v", ErrInvalidFormat, err)
			}
			piece.score = math.Float32frombits(b)
		case field == 3 && wire == pbWireVarint:
			v, err := r.readVarint()
			if err != nil {
				return piece, fmt.Errorf("%w: piece type: %v", ErrInvalidFormat, err)
			}
			piece.typ = int32(v)
		default:
			if err := r.skip(wire); err != nil {
				return piece, fmt.Errorf("%w: piece field: %v", ErrInvalidFormat, err)
			}
		}
	}
	return piece, nil
}

func validateSPMNormalizerSpec(raw []byte) error {
	r := &pbReader{b: raw}
	for {
		field, wire, err := r.readKey()
		if err != nil {
			break
		}
		switch {
		case (field == 1 || field == 2) && wire == pbWireBytes:
			if _, err := r.readBytes(); err != nil {
				return fmt.Errorf("%w: normalizer_spec: %v", ErrInvalidFormat, err)
			}
		case (field == 3 || field == 4 || field == 5) && wire == pbWireVarint:
			if _, err := r.readVarint(); err != nil {
				return fmt.Errorf("%w: normalizer_spec flag: %v", ErrInvalidFormat, err)
			}
		default:
			if err := r.skip(wire); err != nil {
				return fmt.Errorf("%w: normalizer_spec: %v", ErrInvalidFormat, err)
			}
		}
	}
	return nil
}

// ArrayBytes returns the resident byte size of the backing double-array trie.
func (m *SentencePiece) ArrayBytes() uint64 {
	if m == nil || m.vocab == nil {
		return 0
	}
	return m.vocab.arrayBytes()
}

// ScoresBytes returns the resident byte size of the piece score table.
func (m *SentencePiece) ScoresBytes() uint64 {
	if m == nil || m.vocab == nil {
		return 0
	}
	return m.vocab.scoresBytes()
}

// Count returns the number of Unigram pieces in the highest-scoring Viterbi segmentation.
func (m *SentencePiece) Count(text string) int {
	if m == nil || m.vocab == nil || text == "" {
		return 0
	}
	s := m.normalize(text)
	if s == "" {
		return 0
	}
	if !m.splitMetaspace {
		return m.vocab.count(s)
	}
	total := 0
	for _, chunk := range splitSPMPreTokens(s) {
		total += m.vocab.count(chunk)
	}
	return total
}

// TrimToLimit returns the longest rune prefix of text with Count(prefix) <= limit.
func (m *SentencePiece) TrimToLimit(text string, limit int) string {
	return trimToRuneLimitByCount(text, limit, m.Count)
}

// Encode returns the piece IDs for the highest-scoring Viterbi segmentation.
func (m *SentencePiece) Encode(text string) []int32 {
	if m == nil || m.vocab == nil || text == "" {
		return nil
	}
	s := m.normalize(text)
	if s == "" {
		return nil
	}
	if !m.splitMetaspace {
		return m.vocab.tokenIDs(s)
	}
	var ids []int32
	for _, chunk := range splitSPMPreTokens(s) {
		ids = append(ids, m.vocab.tokenIDs(chunk)...)
	}
	return ids
}

// Tokens returns the piece strings corresponding to Encode(text).
func (m *SentencePiece) Tokens(text string) []string {
	ids := m.Encode(text)
	if len(ids) == 0 {
		return nil
	}
	names := make([]string, len(ids))
	for i, id := range ids {
		if id >= 0 && int(id) < len(m.pieces) {
			names[i] = m.pieces[id].text
		}
	}
	return names
}

func (m *SentencePiece) normalize(text string) string {
	if text == "" {
		return ""
	}
	s := collapseDoubleSpaces(spmNormalizerLite(m.normalizer(text)))
	if s == "" {
		return ""
	}
	var b strings.Builder
	b.Grow(len(s) + 3)
	b.WriteRune(spmPreTokenSpace)
	prevSpace := false
	for i, r := range s {
		if unicode.IsSpace(r) {
			if prevSpace || i == 0 {
				prevSpace = true
				continue
			}
			prevSpace = true
			b.WriteRune(spmPreTokenSpace)
			continue
		}
		prevSpace = false
		b.WriteRune(r)
	}
	return b.String()
}

func spmNormalizerLite(s string) string {
	if !strings.ContainsFunc(s, isSPMCharmapSpecial) {
		return s
	}
	var b strings.Builder
	b.Grow(len(s))
	for _, r := range s {
		switch {
		case isSPMDeleted(r):
			continue
		case isSPMCharmapSpace(r):
			b.WriteByte(' ')
		default:
			b.WriteRune(r)
		}
	}
	return b.String()
}

func isSPMCharmapSpecial(r rune) bool {
	return isSPMDeleted(r) || isSPMCharmapSpace(r)
}

func isSPMCharmapSpace(r rune) bool {
	switch r {
	case '\u200B', '\u200C', '\u200D', '\uFEFF', '\u2581':
		return true
	default:
		return false
	}
}

func isSPMDeleted(r rune) bool {
	switch {
	case r >= 0x0001 && r <= 0x0008:
		return true
	case r == 0x000B || r == 0x000C:
		return true
	case r >= 0x000E && r <= 0x001F:
		return true
	case r >= 0x007F && r <= 0x0084:
		return true
	case r >= 0x0086 && r <= 0x009F:
		return true
	default:
		return false
	}
}

func collapseDoubleSpaces(s string) string {
	if !strings.Contains(s, "  ") {
		return s
	}
	var b strings.Builder
	b.Grow(len(s))
	prevSpace := false
	for _, r := range s {
		if r == ' ' {
			if prevSpace {
				continue
			}
			prevSpace = true
			b.WriteByte(' ')
			continue
		}
		prevSpace = false
		b.WriteRune(r)
	}
	return b.String()
}

func splitSPMPreTokens(s string) []string {
	if s == "" {
		return nil
	}
	chunks := make([]string, 0, strings.Count(s, string(spmPreTokenSpace))+1)
	start := 0
	for i, r := range s {
		if r == spmPreTokenSpace && i > start {
			chunks = append(chunks, s[start:i])
			start = i
		}
	}
	return append(chunks, s[start:])
}

// ---------------------------------------------------------------------------
// Minimal protobuf wire reader (zero external deps)
// ---------------------------------------------------------------------------

const (
	pbWireVarint  = 0
	pbWireFixed64 = 1
	pbWireBytes   = 2
	pbWireFixed32 = 5
)

var errPBEOF = errors.New("unexpected EOF")

type pbReader struct {
	b []byte
	i int
}

func (r *pbReader) readKey() (int, int, error) {
	v, err := r.readVarint()
	if err != nil {
		return 0, 0, err
	}
	return int(v >> 3), int(v & 7), nil
}

func (r *pbReader) readVarint() (uint64, error) {
	var value uint64
	var shift uint
	for {
		if r.i >= len(r.b) {
			return 0, errPBEOF
		}
		c := r.b[r.i]
		r.i++
		value |= uint64(c&0x7F) << shift
		if c&0x80 == 0 {
			return value, nil
		}
		shift += 7
		if shift > 63 {
			return 0, errors.New("varint overflow")
		}
	}
}

func (r *pbReader) readBytes() ([]byte, error) {
	length, err := r.readVarint()
	if err != nil {
		return nil, err
	}
	if uint64(r.i)+length > uint64(len(r.b)) {
		return nil, errPBEOF
	}
	out := r.b[r.i : r.i+int(length)]
	r.i += int(length)
	return out, nil
}

func (r *pbReader) readFixed32() (uint32, error) {
	if r.i+4 > len(r.b) {
		return 0, errPBEOF
	}
	v := binary.LittleEndian.Uint32(r.b[r.i : r.i+4])
	r.i += 4
	return v, nil
}

func (r *pbReader) skip(wire int) error {
	switch wire {
	case pbWireVarint:
		_, err := r.readVarint()
		return err
	case pbWireFixed64:
		if r.i+8 > len(r.b) {
			return errPBEOF
		}
		r.i += 8
		return nil
	case pbWireBytes:
		_, err := r.readBytes()
		return err
	case pbWireFixed32:
		_, err := r.readFixed32()
		return err
	default:
		return fmt.Errorf("unsupported wire type %d", wire)
	}
}
