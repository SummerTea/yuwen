package pattern

import (
	"sort"
	"strings"
)

// RedactFunc maps a matched entity to its replacement string during Redact.
type RedactFunc func(m Match) string

// DefaultMask returns a format-preserving redacted string for m:
//   - KindEmail:    "a***@domain.com"
//   - KindCNPhone:  "138****5678" (or "***-****" fallback)
//   - KindCNIDCard: "110105********123X"
//   - KindIPv4:     "[REDACTED_IP]"
//   - KindURL:      "[REDACTED_URL]"
func DefaultMask(m Match) string {
	switch m.Kind {
	case KindEmail:
		local, domain, ok := strings.Cut(m.Text, "@")
		if !ok || local == "" {
			return "[REDACTED_EMAIL]"
		}
		return local[:1] + "***@" + domain
	case KindCNPhone:
		runes := []rune(m.Text)
		if len(runes) >= 8 {
			return string(runes[:len(runes)-8]) + "****" + string(runes[len(runes)-4:])
		}
		return "[REDACTED_PHONE]"
	case KindCNIDCard:
		if len(m.Text) == 18 {
			return m.Text[:6] + "********" + m.Text[14:]
		}
		return "[REDACTED_ID_CARD]"
	case KindIPv4:
		return "[REDACTED_IP]"
	case KindURL:
		return "[REDACTED_URL]"
	default:
		return "[REDACTED]"
	}
}

// PlaceholderMask replaces each matched entity with a canonical kind placeholder
// ("[EMAIL]", "[URL]", "[IP]", "[ID_CARD]", "[PHONE]").
func PlaceholderMask(m Match) string {
	switch m.Kind {
	case KindEmail:
		return "[EMAIL]"
	case KindURL:
		return "[URL]"
	case KindIPv4:
		return "[IP]"
	case KindCNIDCard:
		return "[ID_CARD]"
	case KindCNPhone:
		return "[PHONE]"
	default:
		return "[REDACTED]"
	}
}

// Redact replaces all matches in text using fn without mutating the caller's
// matches slice. If fn is nil, DefaultMask is used. Out-of-bounds or overlapping
// matches are skipped safely.
func Redact(text string, matches []Match, fn RedactFunc) string {
	if text == "" || len(matches) == 0 {
		return text
	}
	if fn == nil {
		fn = DefaultMask
	}
	sorted := make([]Match, len(matches))
	copy(sorted, matches)
	sort.Slice(sorted, func(i, j int) bool {
		if sorted[i].Start != sorted[j].Start {
			return sorted[i].Start < sorted[j].Start
		}
		return sorted[i].End > sorted[j].End
	})

	var b strings.Builder
	b.Grow(len(text))
	cursor := 0
	for _, m := range sorted {
		if m.Start < cursor || m.Start < 0 || m.End > len(text) || m.Start >= m.End {
			continue
		}
		b.WriteString(text[cursor:m.Start])
		b.WriteString(fn(m))
		cursor = m.End
	}
	b.WriteString(text[cursor:])
	return b.String()
}

// RedactText extracts matches of kinds (all kinds when omitted) and returns
// both the redacted string and the extracted matches.
func RedactText(text string, fn RedactFunc, kinds ...Kind) (string, []Match) {
	matches := Extract(text, kinds...)
	if len(matches) == 0 {
		return text, nil
	}
	return Redact(text, matches, fn), matches
}
