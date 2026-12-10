package pattern

import (
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"
)

// Kind identifies the category of an extracted entity.
type Kind string

const (
	// KindEmail identifies email addresses.
	KindEmail Kind = "email"
	// KindURL identifies http/https/ftp/file URLs and www. domain links.
	KindURL Kind = "url"
	// KindIPv4 identifies dotted-quad IPv4 addresses.
	KindIPv4 Kind = "ipv4"
	// KindCNIDCard identifies validated 18-digit Chinese national ID numbers.
	KindCNIDCard Kind = "cn_id_card"
	// KindCNPhone identifies Chinese mobile, landline, and 400/800 numbers.
	KindCNPhone Kind = "cn_phone"
)

// Match represents a single extracted entity with UTF-8 byte offsets [Start, End).
type Match struct {
	Kind  Kind
	Text  string
	Start int
	End   int
}

var (
	reEmail    = regexp.MustCompile(`[a-zA-Z0-9_%+-]+(?:\.[a-zA-Z0-9_%+-]+)*@(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)+[a-zA-Z]{2,63}`)
	reURL      = regexp.MustCompile(`(?:https?|ftp|file)://[^\s<>"'\x00-\x1f\x7f\x{3000}-\x{303f}\x{ff00}-\x{ffef}\p{Han}]+|www\.[^\s<>"'\x00-\x1f\x7f\x{3000}-\x{303f}\x{ff00}-\x{ffef}\p{Han}]+`)
	reIPv4     = regexp.MustCompile(`(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?:\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3}`)
	reCNIDCard = regexp.MustCompile(`(?:1[1-5]|2[1-3]|3[1-7]|4[1-6]|5[0-4]|6[1-5]|71|81|82|91)\d{4}(?:18|19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[0-9xX]`)

	reCNMobile   = regexp.MustCompile(`(?:\+86[- ]?)?1[3-9]\d(?:[- ]?\d{4}){2}`)
	reCNLandline = regexp.MustCompile(`(?:[(（]0\d{2,3}[)）][- ]?\d{7,8}|0\d{2,3}[- ]\d{7,8}|(?:400|800)[- ]\d{3,4}[- ]\d{3,4})`)
)

var cnIDWeights = [17]int{7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2}

const cnIDCheckDigits = "10X98765432"

var cnProvinceCodes = map[string]struct{}{
	"11": {}, "12": {}, "13": {}, "14": {}, "15": {},
	"21": {}, "22": {}, "23": {},
	"31": {}, "32": {}, "33": {}, "34": {}, "35": {}, "36": {}, "37": {},
	"41": {}, "42": {}, "43": {}, "44": {}, "45": {}, "46": {},
	"50": {}, "51": {}, "52": {}, "53": {}, "54": {},
	"61": {}, "62": {}, "63": {}, "64": {}, "65": {},
	"71": {}, "81": {}, "82": {}, "91": {},
}

// Extract extracts non-overlapping matches of kinds (or all five kinds when
// kinds is empty), sorted deterministically by Start ascending and End descending.
func Extract(text string, kinds ...Kind) []Match {
	if text == "" {
		return nil
	}
	want := make(map[Kind]bool, 5)
	if len(kinds) == 0 {
		want[KindURL] = true
		want[KindEmail] = true
		want[KindCNIDCard] = true
		want[KindIPv4] = true
		want[KindCNPhone] = true
	} else {
		for _, k := range kinds {
			want[k] = true
		}
	}

	var all []Match
	if want[KindURL] {
		all = append(all, ExtractURLs(text)...)
	}
	if want[KindEmail] {
		all = append(all, ExtractEmails(text)...)
	}
	if want[KindCNIDCard] {
		all = append(all, ExtractCNIDCards(text)...)
	}
	if want[KindIPv4] {
		all = append(all, ExtractIPv4(text)...)
	}
	if want[KindCNPhone] {
		all = append(all, ExtractCNPhones(text)...)
	}
	if len(all) == 0 {
		return nil
	}
	return resolveOverlaps(all)
}

// ExtractEmails extracts email addresses with ASCII identifier boundaries.
func ExtractEmails(text string) []Match {
	if text == "" {
		return nil
	}
	locs := reEmail.FindAllStringIndex(text, -1)
	var out []Match
	for _, loc := range locs {
		s, e := loc[0], loc[1]
		if s > 0 {
			r, _ := utf8.DecodeLastRuneInString(text[:s])
			if isEmailBoundaryBlock(r) {
				continue
			}
		}
		if e < len(text) {
			r, _ := utf8.DecodeRuneInString(text[e:])
			if isEmailBoundaryBlock(r) {
				continue
			}
		}
		out = append(out, Match{Kind: KindEmail, Text: text[s:e], Start: s, End: e})
	}
	return out
}

// ExtractURLs extracts http/https/ftp/file URLs and www. domain links while
// stripping unbalanced trailing punctuation.
func ExtractURLs(text string) []Match {
	if text == "" {
		return nil
	}
	locs := reURL.FindAllStringIndex(text, -1)
	var out []Match
	for _, loc := range locs {
		s, e := loc[0], loc[1]
		cand := text[s:e]
		if strings.HasPrefix(strings.ToLower(cand), "www.") && s > 0 {
			prev, _ := utf8.DecodeLastRuneInString(text[:s])
			if isASCIILetter(prev) || isASCIIDigit(prev) || prev == '.' || prev == '/' || prev == '-' || prev == '_' {
				continue
			}
		}
		e = trimURLTrailing(text, s, e)
		if e <= s {
			continue
		}
		trimmed := text[s:e]
		if !isValidURLCandidate(trimmed) {
			continue
		}
		out = append(out, Match{Kind: KindURL, Text: trimmed, Start: s, End: e})
	}
	return out
}

// ExtractIPv4 extracts valid dotted-quad IPv4 addresses.
func ExtractIPv4(text string) []Match {
	if text == "" {
		return nil
	}
	locs := reIPv4.FindAllStringIndex(text, -1)
	var out []Match
	for _, loc := range locs {
		s, e := loc[0], loc[1]
		if s > 0 {
			prev := text[s-1]
			if isASCIIDigit(rune(prev)) || (prev == '.' && s >= 2 && isASCIIDigit(rune(text[s-2]))) {
				continue
			}
		}
		if e < len(text) {
			next := text[e]
			if isASCIIDigit(rune(next)) || (next == '.' && e+1 < len(text) && isASCIIDigit(rune(text[e+1]))) {
				continue
			}
		}
		out = append(out, Match{Kind: KindIPv4, Text: text[s:e], Start: s, End: e})
	}
	return out
}

// ExtractCNIDCards extracts 18-digit Chinese national ID numbers verified via
// province code, real calendar date, and GB 11643-1999 checksum.
func ExtractCNIDCards(text string) []Match {
	if text == "" {
		return nil
	}
	locs := reCNIDCard.FindAllStringIndex(text, -1)
	var out []Match
	for _, loc := range locs {
		s, e := loc[0], loc[1]
		if s > 0 {
			r, _ := utf8.DecodeLastRuneInString(text[:s])
			if isASCIIAlnum(r) {
				continue
			}
		}
		if e < len(text) {
			r, _ := utf8.DecodeRuneInString(text[e:])
			if isASCIIAlnum(r) {
				continue
			}
		}
		id := text[s:e]
		if !ValidateCNIDCard(id) {
			continue
		}
		out = append(out, Match{Kind: KindCNIDCard, Text: id, Start: s, End: e})
	}
	return out
}

// ValidateCNIDCard validates an 18-digit Chinese national ID number according
// to province code, calendar date, and GB 11643-1999 weighted mod-11 checksum.
func ValidateCNIDCard(id string) bool {
	if len(id) != 18 {
		return false
	}
	if _, ok := cnProvinceCodes[id[:2]]; !ok {
		return false
	}
	for i := 0; i < 17; i++ {
		if id[i] < '0' || id[i] > '9' {
			return false
		}
	}
	last := id[17]
	if (last < '0' || last > '9') && last != 'x' && last != 'X' {
		return false
	}
	year, _ := strconv.Atoi(id[6:10])
	month, _ := strconv.Atoi(id[10:12])
	day, _ := strconv.Atoi(id[12:14])
	dt := time.Date(year, time.Month(month), day, 0, 0, 0, 0, time.UTC)
	if dt.Year() != year || int(dt.Month()) != month || dt.Day() != day {
		return false
	}
	sum := 0
	for i := 0; i < 17; i++ {
		sum += int(id[i]-'0') * cnIDWeights[i]
	}
	want := cnIDCheckDigits[sum%11]
	if last == 'x' {
		last = 'X'
	}
	return last == want
}

// ExtractCNPhones extracts Chinese mobile numbers, parenthesized/dashed landlines,
// and 400/800 service hotlines.
func ExtractCNPhones(text string) []Match {
	if text == "" {
		return nil
	}
	var out []Match

	for _, loc := range reCNMobile.FindAllStringIndex(text, -1) {
		s, e := loc[0], loc[1]
		if !validPhoneBoundary(text, s, e) {
			continue
		}
		if text[s] != '+' && s > 0 && text[s-1] == '+' {
			continue
		}
		out = append(out, Match{Kind: KindCNPhone, Text: text[s:e], Start: s, End: e})
	}
	for _, loc := range reCNLandline.FindAllStringIndex(text, -1) {
		s, e := loc[0], loc[1]
		if !validPhoneBoundary(text, s, e) {
			continue
		}
		cand := text[s:e]
		if !validLandlineFormat(cand) {
			continue
		}
		out = append(out, Match{Kind: KindCNPhone, Text: cand, Start: s, End: e})
	}
	if len(out) == 0 {
		return nil
	}
	return resolveOverlaps(out)
}

func validPhoneBoundary(text string, s, e int) bool {
	if s > 0 {
		r, _ := utf8.DecodeLastRuneInString(text[:s])
		if isASCIIDigit(r) {
			return false
		}
	}
	if e < len(text) {
		r, _ := utf8.DecodeRuneInString(text[e:])
		if isASCIIDigit(r) {
			return false
		}
		if r == '-' && e+1 < len(text) && isASCIIDigit(rune(text[e+1])) {
			return false
		}
	}
	return true
}

func validLandlineFormat(s string) bool {
	if strings.HasPrefix(s, "(") {
		return strings.ContainsRune(s, ')')
	}
	if strings.HasPrefix(s, "（") {
		return strings.ContainsRune(s, '）')
	}
	if strings.HasPrefix(s, "400") || strings.HasPrefix(s, "800") {
		digits := 0
		for i := 0; i < len(s); i++ {
			if s[i] >= '0' && s[i] <= '9' {
				digits++
			}
		}
		return digits == 10 || digits == 11
	}
	return true
}

func resolveOverlaps(matches []Match) []Match {
	sort.Slice(matches, func(i, j int) bool {
		if matches[i].Start != matches[j].Start {
			return matches[i].Start < matches[j].Start
		}
		if matches[i].End != matches[j].End {
			return matches[i].End > matches[j].End
		}
		return kindPriority(matches[i].Kind) > kindPriority(matches[j].Kind)
	})

	out := make([]Match, 0, len(matches))
	lastEnd := 0
	for _, m := range matches {
		if m.Start < lastEnd {
			continue
		}
		out = append(out, m)
		lastEnd = m.End
	}
	return out
}

func kindPriority(k Kind) int {
	switch k {
	case KindURL:
		return 5
	case KindEmail:
		return 4
	case KindCNIDCard:
		return 3
	case KindIPv4:
		return 2
	case KindCNPhone:
		return 1
	default:
		return 0
	}
}

func trimURLTrailing(text string, start, end int) int {
	for end > start {
		r, sz := utf8.DecodeLastRuneInString(text[start:end])
		switch r {
		case '.', ',', ';', ':', '!', '?', '\'', '"', ')', ']', '}', '>', '”', '’', '》', '）', '】', '」':
			if r == ')' || r == ']' || r == '}' {
				openCh := byte('(')
				closeCh := byte(')')
				switch r {
				case ']':
					openCh, closeCh = '[', ']'
				case '}':
					openCh, closeCh = '{', '}'
				}
				sub := text[start:end]
				if strings.Count(sub, string(openCh)) >= strings.Count(sub, string(closeCh)) {
					return end
				}
			}
			end -= sz
		default:
			return end
		}
	}
	return end
}

func isValidURLCandidate(s string) bool {
	lower := strings.ToLower(s)
	if strings.HasPrefix(lower, "www.") {
		rest := s[4:]
		dot := strings.IndexByte(rest, '.')
		return dot > 0 && dot+1 < len(rest)
	}
	idx := strings.Index(s, "://")
	if idx < 0 {
		return false
	}
	rest := s[idx+3:]
	return rest != "" && rest != "/"
}

func isEmailBoundaryBlock(r rune) bool {
	return isASCIIAlnum(r) || r == '.' || r == '-' || r == '_'
}

func isASCIIAlnum(r rune) bool {
	return isASCIILetter(r) || isASCIIDigit(r)
}

func isASCIILetter(r rune) bool {
	return (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z')
}

func isASCIIDigit(r rune) bool {
	return r >= '0' && r <= '9'
}
