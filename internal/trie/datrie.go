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
//  Modified/derived for github.com/SummerTea/yuwen (package internal/trie)
//  from RAGFlow internal/tokenizer/datrie.go: exported DoubleArray API,
//  negative-value guard, baseUsed bounds guard, and helper traversal methods.

package trie

import (
	"errors"
	"math/bits"
	"sort"
	"strings"
)

const (
	daValueFlag    = uint32(1) << 31 // the unit holds a terminal value
	daValueMask    = daValueFlag - 1
	daLeafFlag     = uint32(1) << 8 // the node has a terminal value at base+0
	daBaseShift    = 9
	daMaxBase      = daValueMask >> daBaseShift
	daBlockSlots   = 256
	daInitCap      = 1024
	daSearchWindow = 1024
)

var (
	// ErrEmptyKey is returned when keys is empty or contains an empty string.
	ErrEmptyKey = errors.New("yuwen/trie: empty key")
	// ErrNULKey is returned when a key contains a NUL byte (reserved for terminal slots).
	ErrNULKey = errors.New("yuwen/trie: key contains NUL byte")
	// ErrMismatch is returned when len(keys) != len(values).
	ErrMismatch = errors.New("yuwen/trie: key and value counts differ")
	// ErrTooLarge is returned when the double array exceeds the 22-bit base offset limit.
	ErrTooLarge = errors.New("yuwen/trie: slots exceed the 22-bit offset limit")
	// ErrNegativeValue is returned when any value is negative (bit 31 is reserved).
	ErrNegativeValue = errors.New("yuwen/trie: negative value is not supported")
)

// DoubleArray is an immutable compact double-array trie mapping UTF-8/byte
// keys to non-negative int32 values. It is safe for concurrent readers.
type DoubleArray struct {
	units []uint32
}

// Build constructs a compact double-array trie associating keys[i] with
// values[i]. Duplicate keys keep the first occurrence in input order.
func Build(keys []string, values []int32) (*DoubleArray, error) {
	if len(keys) == 0 {
		return nil, ErrEmptyKey
	}
	if len(keys) != len(values) {
		return nil, ErrMismatch
	}

	order := make([]int32, len(keys))
	for i := range order {
		if values[i] < 0 {
			return nil, ErrNegativeValue
		}
		order[i] = int32(i)
	}
	sort.Slice(order, func(a, b int) bool {
		ka, kb := keys[order[a]], keys[order[b]]
		if ka != kb {
			return ka < kb
		}
		return order[a] < order[b]
	})

	sortedKeys := make([]string, 0, len(keys))
	sortedValues := make([]int32, 0, len(keys))
	for _, idx := range order {
		key := keys[idx]
		if key == "" {
			return nil, ErrEmptyKey
		}
		if strings.IndexByte(key, 0) >= 0 {
			return nil, ErrNULKey
		}
		if n := len(sortedKeys); n > 0 && sortedKeys[n-1] == key {
			continue
		}
		sortedKeys = append(sortedKeys, key)
		sortedValues = append(sortedValues, values[idx])
	}

	b := &daBuilder{
		units: make([]uint32, daInitCap),
		used:  make([]uint64, daInitCap/64),
		bases: make([]uint64, daInitCap/64),
		end:   1,
	}
	b.markUsed(0)
	if err := b.fill(0, sortedKeys, sortedValues, 0); err != nil {
		return nil, err
	}
	units := make([]uint32, b.end)
	copy(units, b.units)
	return &DoubleArray{units: units}, nil
}

// Len returns the number of slots in the double array.
func (t *DoubleArray) Len() int {
	if t == nil {
		return 0
	}
	return len(t.units)
}

// ArrayBytes returns the resident byte size of the double array (4 bytes per slot).
func (t *DoubleArray) ArrayBytes() uint64 {
	if t == nil {
		return 0
	}
	return uint64(len(t.units)) * 4
}

// Step returns the child slot reached from node by byte c.
func (t *DoubleArray) Step(node uint32, c byte) (uint32, bool) {
	if t == nil || int(node) >= len(t.units) {
		return 0, false
	}
	next := (t.units[node] >> daBaseShift) + uint32(c)
	if next >= uint32(len(t.units)) {
		return 0, false
	}
	u := t.units[next]
	if u&daValueFlag != 0 || byte(u) != c {
		return 0, false
	}
	return next, true
}

// Value returns the terminal value stored at node, if node terminates a key.
func (t *DoubleArray) Value(node uint32) (int32, bool) {
	if t == nil || int(node) >= len(t.units) {
		return 0, false
	}
	u := t.units[node]
	if u&daLeafFlag == 0 {
		return 0, false
	}
	base := u >> daBaseShift
	if base >= uint32(len(t.units)) {
		return 0, false
	}
	return int32(t.units[base] & daValueMask), true
}

// ExactMatch looks up key and returns its value if present.
func (t *DoubleArray) ExactMatch(key string) (int32, bool) {
	if t == nil || len(t.units) == 0 || key == "" {
		return 0, false
	}
	node := uint32(0)
	for i := 0; i < len(key); i++ {
		next, ok := t.Step(node, key[i])
		if !ok {
			return 0, false
		}
		node = next
	}
	return t.Value(node)
}

// HasPrefixAt reports whether any key in the trie matches a prefix of s[offset:].
func (t *DoubleArray) HasPrefixAt(s string, offset int) bool {
	if t == nil || len(t.units) == 0 || offset < 0 || offset >= len(s) {
		return false
	}
	units := t.units
	last := uint32(len(units)) - 1
	base := units[0] >> daBaseShift
	for j := offset; j < len(s); j++ {
		next := base + uint32(s[j])
		if next > last {
			return false
		}
		u := units[next]
		if u&daValueFlag != 0 || byte(u) != s[j] {
			return false
		}
		base = u >> daBaseShift
		if u&daLeafFlag != 0 {
			return true
		}
	}
	return false
}

// CommonPrefixSearch visits every key matching a prefix of s[offset:], passing
// the absolute end byte index in s and the terminal value. Iteration stops early
// if fn returns false.
func (t *DoubleArray) CommonPrefixSearch(s string, offset int, fn func(end int, val int32) bool) {
	if t == nil || len(t.units) == 0 || offset < 0 || offset >= len(s) || fn == nil {
		return
	}
	units := t.units
	last := uint32(len(units)) - 1
	base := units[0] >> daBaseShift
	for j := offset; j < len(s); j++ {
		next := base + uint32(s[j])
		if next > last {
			return
		}
		u := units[next]
		if u&daValueFlag != 0 || byte(u) != s[j] {
			return
		}
		base = u >> daBaseShift
		if u&daLeafFlag != 0 {
			val := int32(units[base] & daValueMask)
			if !fn(j+1, val) {
				return
			}
		}
	}
}

type daBuilder struct {
	units []uint32
	used  []uint64
	bases []uint64
	end   uint32
}

func (b *daBuilder) fill(node uint32, keys []string, values []int32, depth int) error {
	terminal := len(keys[0]) == depth
	rest := 0
	if terminal {
		rest = 1
	}
	labels := make([]byte, 0, 8)
	for i := rest; i < len(keys); i++ {
		if label := keys[i][depth]; len(labels) == 0 || labels[len(labels)-1] != label {
			labels = append(labels, label)
		}
	}

	base, err := b.allocate(labels, terminal)
	if err != nil {
		return err
	}
	b.units[node] |= base << daBaseShift
	if terminal {
		b.units[node] |= daLeafFlag
		b.units[base] = daValueFlag | uint32(values[0])
	}
	for _, label := range labels {
		b.units[base+uint32(label)] = uint32(label)
	}

	for i := rest; i < len(keys); {
		label := keys[i][depth]
		end := i + 1
		for end < len(keys) && keys[end][depth] == label {
			end++
		}
		if err := b.fill(base+uint32(label), keys[i:end], values[i:end], depth+1); err != nil {
			return err
		}
		i = end
	}
	return nil
}

func (b *daBuilder) allocate(labels []byte, terminal bool) (uint32, error) {
	anchor := uint32(0)
	if len(labels) > 0 && !terminal {
		anchor = uint32(labels[0])
	}
	start := uint32(1)
	if b.end > daSearchWindow {
		start = b.end - daSearchWindow
	}
	for s := start; ; {
		free, ok := b.nextFree(s)
		if !ok {
			break
		}
		if free >= anchor {
			base := free - anchor
			if base >= 1 && b.validBase(base, labels, terminal) {
				return b.take(base, labels, terminal), nil
			}
		}
		s = free + 1
	}
	base := b.end
	if base < 1 {
		base = 1
	}
	if base > daMaxBase {
		return 0, ErrTooLarge
	}
	return b.take(base, labels, terminal), nil
}

func (b *daBuilder) validBase(base uint32, labels []byte, terminal bool) bool {
	if base > daMaxBase || b.baseUsed(base) {
		return false
	}
	if terminal && !b.slotFree(base) {
		return false
	}
	for _, label := range labels {
		if !b.slotFree(base + uint32(label)) {
			return false
		}
	}
	return true
}

func (b *daBuilder) take(base uint32, labels []byte, terminal bool) uint32 {
	b.grow(base + daBlockSlots)
	b.bases[base>>6] |= uint64(1) << (base & 63)
	if terminal {
		b.markUsed(base)
	}
	for _, label := range labels {
		b.markUsed(base + uint32(label))
	}
	if end := base + daBlockSlots; end > b.end {
		b.end = end
	}
	return base
}

func (b *daBuilder) baseUsed(base uint32) bool {
	word := int(base >> 6)
	if word >= len(b.bases) {
		return false
	}
	return b.bases[word]&(uint64(1)<<(base&63)) != 0
}

func (b *daBuilder) slotFree(slot uint32) bool {
	word := slot >> 6
	if word >= uint32(len(b.used)) {
		return true
	}
	return b.used[word]&(uint64(1)<<(slot&63)) == 0
}

func (b *daBuilder) markUsed(slot uint32) {
	b.grow(slot + 1)
	b.used[slot>>6] |= uint64(1) << (slot & 63)
}

func (b *daBuilder) nextFree(s uint32) (uint32, bool) {
	if s >= b.end {
		return 0, false
	}
	word := s >> 6
	free := ^b.used[word] &^ (uint64(1)<<(s&63) - 1)
	for {
		if free != 0 {
			slot := word<<6 | uint32(bits.TrailingZeros64(free))
			if slot < b.end {
				return slot, true
			}
			return 0, false
		}
		word++
		if word<<6 >= b.end {
			return 0, false
		}
		free = ^b.used[word]
	}
}

func (b *daBuilder) grow(n uint32) {
	if uint32(len(b.units)) >= n {
		return
	}
	size := uint32(len(b.units))
	for size < n {
		size += size/8 + daBlockSlots
	}
	size = (size + 255) &^ 255
	if size > uint32(len(b.used))*64 {
		words := size / 64
		used := make([]uint64, words)
		copy(used, b.used)
		b.used = used
		bases := make([]uint64, words)
		copy(bases, b.bases)
		b.bases = bases
	}
	units := make([]uint32, size)
	copy(units, b.units)
	b.units = units
}
