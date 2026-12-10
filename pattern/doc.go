// Package pattern provides pure-Go (RE2) entity extraction and offset-based
// redaction for common structured identifiers: Email, URL, IPv4, Chinese 18-digit
// national ID cards (with calendar and GB 11643-1999 checksum verification), and
// Chinese mobile/landline/400/800 phone numbers.
//
// All matching uses Go's linear-time RE2 regexp engine with explicit rune
// boundary verification (zero lookahead/lookbehind) and returns deterministic,
// non-overlapping UTF-8 byte offsets.
package pattern
