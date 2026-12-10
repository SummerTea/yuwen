//go:build cgo

package raganalyzer

/*
#cgo CFLAGS: -O2 -I${SRCDIR}/cpp -I${SRCDIR}/cpp/opencc -I${SRCDIR}/cpp/pcre2 -DHAVE_CONFIG_H -DPCRE2_CODE_UNIT_WIDTH=8 -DPCRE2_STATIC
#cgo CXXFLAGS: -std=c++20 -O2 -I${SRCDIR}/cpp -I${SRCDIR}/cpp/opencc -I${SRCDIR}/cpp/stemmer -I${SRCDIR}/cpp/pcre2 -DPCRE2_STATIC
#cgo darwin LDFLAGS: -lm
#cgo linux LDFLAGS: -lstdc++ -lm -lpthread
#cgo windows LDFLAGS: -lstdc++ -lm -lpthread

#include <stdlib.h>
#include "cpp/rag_analyzer_c_api.h"
*/
import "C"

import (
	"errors"
	"fmt"
	"unsafe"
)

// Handle wraps an opaque C++ RAGAnalyzer pointer. A single Handle is NOT safe
// for concurrent use; callers must synchronize or pool copied handles.
type Handle struct {
	ptr C.RAGAnalyzerHandle
}

func optionalCString(s string) *C.char {
	if s == "" {
		return nil
	}
	return C.CString(s)
}

func freeOptionalCString(p *C.char) {
	if p != nil {
		C.free(unsafe.Pointer(p))
	}
}

func consumeErrString(errOut *C.char) string {
	if errOut == nil {
		return ""
	}
	defer C.RAGAnalyzer_FreeString(errOut)
	return C.GoString(errOut)
}

// CreateAndLoad creates and initializes a root RAGAnalyzer from explicit paths.
func CreateAndLoad(cfg LoadConfig) (*Handle, error) {
	cDict := optionalCString(cfg.DictFile)
	defer freeOptionalCString(cDict)
	cPOS := optionalCString(cfg.POSFile)
	defer freeOptionalCString(cPOS)
	cCache := optionalCString(cfg.CacheFile)
	defer freeOptionalCString(cCache)
	cWordNet := optionalCString(cfg.WordNetDir)
	defer freeOptionalCString(cWordNet)
	cOpenCC := optionalCString(cfg.OpenCCDir)
	defer freeOptionalCString(cOpenCC)

	cCfg := C.RAGLoadConfig{
		dict_file:   cDict,
		pos_file:    cPOS,
		cache_file:  cCache,
		wordnet_dir: cWordNet,
		opencc_dir:  cOpenCC,
	}

	var cErr *C.char
	ptr := C.RAGAnalyzer_CreateAndLoad(&cCfg, &cErr)
	errMsg := consumeErrString(cErr)
	if ptr == nil {
		if errMsg == "" {
			errMsg = "failed to load analyzer"
		}
		return nil, errors.New(errMsg)
	}
	return &Handle{ptr: ptr}, nil
}

// CreateOverlay derives a new analyzer sharing the base handle's immutable trie
// and lemmatizer, applying the given word additions and removals.
func (h *Handle) CreateOverlay(adds []WordEntry, removes []string) (*Handle, error) {
	if h == nil || h.ptr == nil {
		return nil, errors.New("analyzer handle is nil")
	}

	var cAddsPtr *C.RAGWordEntry
	var cAdds []C.RAGWordEntry
	var toFree []unsafe.Pointer
	defer func() {
		for _, p := range toFree {
			C.free(p)
		}
	}()

	if len(adds) > 0 {
		cAdds = make([]C.RAGWordEntry, len(adds))
		for i, w := range adds {
			cw := C.CString(w.Word)
			toFree = append(toFree, unsafe.Pointer(cw))
			cp := optionalCString(w.POS)
			if cp != nil {
				toFree = append(toFree, unsafe.Pointer(cp))
			}
			cAdds[i] = C.RAGWordEntry{
				word: cw,
				freq: C.int32_t(w.Freq),
				pos:  cp,
			}
		}
		cAddsPtr = &cAdds[0]
	}

	var cRemovesPtr **C.char
	var cRemoves []*C.char
	if len(removes) > 0 {
		cRemoves = make([]*C.char, len(removes))
		for i, r := range removes {
			cr := C.CString(r)
			toFree = append(toFree, unsafe.Pointer(cr))
			cRemoves[i] = cr
		}
		cRemovesPtr = &cRemoves[0]
	}

	var cErr *C.char
	ptr := C.RAGAnalyzer_CreateOverlay(
		h.ptr,
		cAddsPtr,
		C.size_t(len(adds)),
		cRemovesPtr,
		C.size_t(len(removes)),
		&cErr,
	)
	errMsg := consumeErrString(cErr)
	if ptr == nil {
		if errMsg == "" {
			errMsg = "failed to create overlay analyzer"
		}
		return nil, errors.New(errMsg)
	}
	return &Handle{ptr: ptr}, nil
}

// Copy creates an independent worker handle sharing read-only dictionaries.
func (h *Handle) Copy() (*Handle, error) {
	if h == nil || h.ptr == nil {
		return nil, errors.New("analyzer handle is nil")
	}
	ptr := C.RAGAnalyzer_Copy(h.ptr)
	if ptr == nil {
		return nil, errors.New("failed to copy analyzer")
	}
	return &Handle{ptr: ptr}, nil
}

// Close releases the underlying C++ analyzer instance.
func (h *Handle) Close() {
	if h != nil && h.ptr != nil {
		C.RAGAnalyzer_Destroy(h.ptr)
		h.ptr = nil
	}
}

// SetLanguage configures Snowball stemming / diacritic folding for the handle.
func (h *Handle) SetLanguage(lang string) {
	if h == nil || h.ptr == nil {
		return
	}
	cLang := C.CString(lang)
	defer C.free(unsafe.Pointer(cLang))
	C.RAGAnalyzer_SetLanguage(h.ptr, cLang)
}

// SetFineGrained toggles fine-grained mode on TokenizeWithPosition.
func (h *Handle) SetFineGrained(enabled bool) {
	if h == nil || h.ptr == nil {
		return
	}
	C.RAGAnalyzer_SetFineGrained(h.ptr, C.bool(enabled))
}

// SetEnablePosition toggles position tracking on Analyze.
func (h *Handle) SetEnablePosition(enabled bool) {
	if h == nil || h.ptr == nil {
		return
	}
	C.RAGAnalyzer_SetEnablePosition(h.ptr, C.bool(enabled))
}

// Tokenize returns a space-separated string of tokens.
func (h *Handle) Tokenize(text string) (string, error) {
	if h == nil || h.ptr == nil {
		return "", errors.New("analyzer handle is nil")
	}
	cText := C.CString(text)
	defer C.free(unsafe.Pointer(cText))

	cOut := C.RAGAnalyzer_Tokenize(h.ptr, cText)
	if cOut == nil {
		return "", errors.New("tokenize failed")
	}
	defer C.RAGAnalyzer_FreeString(cOut)
	return C.GoString(cOut), nil
}

// TokenizeWithPosition returns tokens with their UTF-8 byte offsets in text.
func (h *Handle) TokenizeWithPosition(text string) ([]TokenWithPos, error) {
	if h == nil || h.ptr == nil {
		return nil, errors.New("analyzer handle is nil")
	}
	cText := C.CString(text)
	defer C.free(unsafe.Pointer(cText))

	cList := C.RAGAnalyzer_TokenizeWithPosition(h.ptr, cText)
	if cList == nil {
		return nil, errors.New("tokenize with position failed")
	}
	defer C.RAGAnalyzer_FreeTokenList(cList)

	count := int(cList.count)
	if count == 0 {
		return nil, nil
	}
	out := make([]TokenWithPos, count)
	stride := unsafe.Sizeof(C.RAGTokenWithPosition{})
	basePtr := unsafe.Pointer(cList.tokens)
	for i := 0; i < count; i++ {
		elem := unsafe.Add(basePtr, uintptr(i)*stride)
		out[i] = TokenWithPos{
			Text:  C.GoString(C.RAGToken_GetText(elem)),
			Start: int(C.RAGToken_GetOffset(elem)),
			End:   int(C.RAGToken_GetEndOffset(elem)),
		}
	}
	return out, nil
}

// FineGrainedTokenize splits space-separated tokens into finer-grained subtokens.
func (h *Handle) FineGrainedTokenize(joinedTokens string) (string, error) {
	if h == nil || h.ptr == nil {
		return "", errors.New("analyzer handle is nil")
	}
	cTokens := C.CString(joinedTokens)
	defer C.free(unsafe.Pointer(cTokens))

	cOut := C.RAGAnalyzer_FineGrainedTokenize(h.ptr, cTokens)
	if cOut == nil {
		return "", fmt.Errorf("fine-grained tokenize failed")
	}
	defer C.RAGAnalyzer_FreeString(cOut)
	return C.GoString(cOut), nil
}

// Freq returns the dictionary frequency of term, or 0 if not found.
func (h *Handle) Freq(term string) int {
	if h == nil || h.ptr == nil || term == "" {
		return 0
	}
	cTerm := C.CString(term)
	defer C.free(unsafe.Pointer(cTerm))
	return int(C.RAGAnalyzer_GetTermFreq(h.ptr, cTerm))
}

// Tag returns the dictionary POS tag of term, or "" if not found.
func (h *Handle) Tag(term string) string {
	if h == nil || h.ptr == nil || term == "" {
		return ""
	}
	cTerm := C.CString(term)
	defer C.free(unsafe.Pointer(cTerm))

	cOut := C.RAGAnalyzer_GetTermTag(h.ptr, cTerm)
	if cOut == nil {
		return ""
	}
	defer C.RAGAnalyzer_FreeString(cOut)
	return C.GoString(cOut)
}
