package normalize

import "unicode"

// Lang identifies the coarse primary script/language family of a text.
type Lang string

const (
	// LangUnknown indicates empty, whitespace-only, or indeterminate input.
	LangUnknown Lang = ""
	// LangZH indicates predominantly Chinese text.
	LangZH Lang = "zh"
	// LangEN indicates predominantly English/ASCII Latin text.
	LangEN Lang = "en"
	// LangOther indicates non-empty text that is neither predominantly Chinese nor English.
	LangOther Lang = "other"
)

func isCJKUnifiedIdeograph(r rune) bool {
	return r >= 0x4E00 && r <= 0x9FFF
}

// HasChinese reports whether s contains at least one CJK unified ideograph
// (U+4E00..U+9FFF).
func HasChinese(s string) bool {
	for _, r := range s {
		if isCJKUnifiedIdeograph(r) {
			return true
		}
	}
	return false
}

// IsChinese reports whether s is predominantly Chinese (over 20% of non-space
// runes are CJK unified ideographs).
func IsChinese(s string) bool {
	var zh, total int
	for _, r := range s {
		if unicode.IsSpace(r) {
			continue
		}
		total++
		if isCJKUnifiedIdeograph(r) {
			zh++
		}
	}
	return total > 0 && float64(zh)/float64(total) > 0.2
}

// IsEnglish reports whether s is predominantly English ASCII text containing at
// least one ASCII letter and no Chinese ideographs.
func IsEnglish(s string) bool {
	if s == "" || HasChinese(s) {
		return false
	}
	var en, total int
	hasLetter := false
	for _, r := range s {
		total++
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') {
			hasLetter = true
			en++
			continue
		}
		if (r >= '0' && r <= '9') || unicode.IsSpace(r) {
			en++
			continue
		}
		switch r {
		case '`', '.', ',', '\'', ':', ';', '/', '"', '?', '<', '>', '!', '(', ')', '-':
			en++
		}
	}
	return total > 0 && hasLetter && float64(en)/float64(total) > 0.8
}

// DetectLanguage classifies text into LangUnknown, LangZH, LangEN, or LangOther.
func DetectLanguage(s string) Lang {
	hasNonSpace := false
	for _, r := range s {
		if !unicode.IsSpace(r) {
			hasNonSpace = true
			break
		}
	}
	if !hasNonSpace {
		return LangUnknown
	}
	if IsChinese(s) {
		return LangZH
	}
	if IsEnglish(s) {
		return LangEN
	}
	return LangOther
}
