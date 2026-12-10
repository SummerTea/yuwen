package count

import (
	"math"
	"unicode"
)

const (
	defaultHeuristicCJKWeight   = 1.0
	defaultHeuristicASCIIWeight = 0.25
	defaultHeuristicOtherWeight = 0.5
)

// HeuristicConfig configures weights per rune class for Heuristic.
// Zero-valued fields fall back to default weights (CJK=1.0, ASCII=0.25, Other=0.5).
type HeuristicConfig struct {
	CJKWeight   float64
	ASCIIWeight float64
	OtherWeight float64
}

// Heuristic is a zero-resource token count estimator suitable when an exact
// model vocabulary is unavailable. Its zero value is ready to use with default
// weights and is safe for concurrent use.
type Heuristic struct {
	cjkWeight   float64
	asciiWeight float64
	otherWeight float64
}

// NewHeuristic creates a Heuristic counter with configured rune weights.
func NewHeuristic(cfg HeuristicConfig) *Heuristic {
	h := &Heuristic{}
	if cfg.CJKWeight > 0 {
		h.cjkWeight = cfg.CJKWeight
	}
	if cfg.ASCIIWeight > 0 {
		h.asciiWeight = cfg.ASCIIWeight
	}
	if cfg.OtherWeight > 0 {
		h.otherWeight = cfg.OtherWeight
	}
	return h
}

func (h *Heuristic) weights() (cjk, ascii, other float64) {
	cjk = defaultHeuristicCJKWeight
	ascii = defaultHeuristicASCIIWeight
	other = defaultHeuristicOtherWeight
	if h == nil {
		return cjk, ascii, other
	}
	if h.cjkWeight > 0 {
		cjk = h.cjkWeight
	}
	if h.asciiWeight > 0 {
		ascii = h.asciiWeight
	}
	if h.otherWeight > 0 {
		other = h.otherWeight
	}
	return cjk, ascii, other
}

// Count returns an estimated token count for text. Empty text returns 0.
func (h *Heuristic) Count(text string) int {
	if text == "" {
		return 0
	}
	cjkW, asciiW, otherW := h.weights()
	var sum float64
	for _, r := range text {
		switch {
		case unicode.Is(unicode.Han, r):
			sum += cjkW
		case r < 0x80:
			sum += asciiW
		default:
			sum += otherW
		}
	}
	n := int(math.Ceil(sum))
	if n < 1 {
		return 1
	}
	return n
}

// TrimToLimit returns the longest rune prefix of text whose estimated token
// count is at most limit.
func (h *Heuristic) TrimToLimit(text string, limit int) string {
	return trimToRuneLimitByCount(text, limit, h.Count)
}
