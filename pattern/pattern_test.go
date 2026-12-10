package pattern

import (
	"reflect"
	"strings"
	"sync"
	"testing"
)

func TestExtractEmailsURLsIPv4(t *testing.T) {
	// Email: adjacent separated by punctuation, CJK neighbor, invalid suffix rejected
	txtEmail := "联系邮箱alice.bob@sub.example.com,carol+1@test.org，忽略bad@123和foo@bar.c1。"
	emails := ExtractEmails(txtEmail)
	if len(emails) != 2 || emails[0].Text != "alice.bob@sub.example.com" || emails[1].Text != "carol+1@test.org" {
		t.Fatalf("ExtractEmails = %+v", emails)
	}
	for _, m := range emails {
		if txtEmail[m.Start:m.End] != m.Text {
			t.Fatalf("email offset mismatch: %+v", m)
		}
	}

	// URL: balanced parens kept, outer parens/CJK punct stripped, prefix www. handled
	txtURL := "详见(https://en.wikipedia.org/wiki/Go_(programming_language))和www.example.com/path?a=1&b=2，以及not.www.fake.com。"
	urls := ExtractURLs(txtURL)
	if len(urls) != 2 {
		t.Fatalf("ExtractURLs got %d: %+v", len(urls), urls)
	}
	if urls[0].Text != "https://en.wikipedia.org/wiki/Go_(programming_language)" {
		t.Fatalf("URL 0 = %q", urls[0].Text)
	}
	if urls[1].Text != "www.example.com/path?a=1&b=2" {
		t.Fatalf("URL 1 = %q", urls[1].Text)
	}

	// IPv4: valid octets, trailing sentence period kept outside match, 5-octet version & >255 rejected
	txtIP := "Server IP is 192.168.1.10. Bad: 256.1.1.1, 1.2.3.4.5, 010.0.0.1 and 12192.168.0.1."
	ips := ExtractIPv4(txtIP)
	if len(ips) != 1 || ips[0].Text != "192.168.1.10" {
		t.Fatalf("ExtractIPv4 = %+v", ips)
	}
}

func TestCNIDCardValidationAndExtraction(t *testing.T) {
	valid1 := "11010519491231002X" // classic GB 11643-1999 test vector
	valid2 := "440524188001010014" // 1880-01-01
	leapOK := "110101200002290013"
	// Compute check digit for 11010120000229001
	sum := 0
	for i := 0; i < 17; i++ {
		sum += int("11010120000229001"[i]-'0') * cnIDWeights[i]
	}
	leapOK = "11010120000229001" + string(cnIDCheckDigits[sum%11])

	if !ValidateCNIDCard(valid1) || !ValidateCNIDCard(valid2) || !ValidateCNIDCard(leapOK) {
		t.Fatalf("expected valid IDs to pass: %s %s %s", valid1, valid2, leapOK)
	}

	// Bad checksum, invalid calendar dates (2023-02-29 non-leap, Apr 31), bad province 99, short length
	badIDs := []string{
		"110105194912310029", // wrong checksum
		"110101202302290010", // 2023 is not leap year
		"110101202204310010", // April 31 invalid
		"990105199001010011", // invalid province 99
		"11010519491231002",  // 17 chars
	}
	for _, bad := range badIDs {
		if ValidateCNIDCard(bad) {
			t.Fatalf("expected invalid ID %q to fail", bad)
		}
	}

	txt := "身份证：" + valid1 + "，失效：110105194912310029，拼接：A" + valid2 + "B。"
	got := ExtractCNIDCards(txt)
	if len(got) != 1 || got[0].Text != valid1 {
		t.Fatalf("ExtractCNIDCards = %+v", got)
	}
}

func TestCNPhonesAndUnifiedExtractAndRedact(t *testing.T) {
	txtPhones := "手机+86 138-1234-5678，座机(010)87654321，分机（0755）23456789，直拨021-55556666，客服400-800-1234，非号138123456789。"
	phones := ExtractCNPhones(txtPhones)
	wantPhones := []string{"+86 138-1234-5678", "(010)87654321", "（0755）23456789", "021-55556666", "400-800-1234"}
	var gotTexts []string
	for _, p := range phones {
		gotTexts = append(gotTexts, p.Text)
	}
	if !reflect.DeepEqual(gotTexts, wantPhones) {
		t.Fatalf("ExtractCNPhones = %#v, want %#v", gotTexts, wantPhones)
	}

	// Cross-kind overlap: URL containing IP and 11-digit number must resolve to URL only.
	mixed := "接口https://192.168.1.10/u/13812345678，邮箱admin@example.com，手机13900001111，身份证11010519491231002X。"
	matches := Extract(mixed)
	if len(matches) != 4 {
		t.Fatalf("Extract mixed got %d matches: %+v", len(matches), matches)
	}
	kinds := []Kind{matches[0].Kind, matches[1].Kind, matches[2].Kind, matches[3].Kind}
	if !reflect.DeepEqual(kinds, []Kind{KindURL, KindEmail, KindCNPhone, KindCNIDCard}) {
		t.Fatalf("Extract kinds = %v", kinds)
	}

	// DefaultMask & non-mutating Redact
	masked, outMatches := RedactText(mixed, nil)
	if len(outMatches) != 4 {
		t.Fatalf("RedactText matches = %d", len(outMatches))
	}
	if !strings.Contains(masked, "[REDACTED_URL]") ||
		!strings.Contains(masked, "a***@example.com") ||
		!strings.Contains(masked, "139****1111") ||
		!strings.Contains(masked, "110105********002X") {
		t.Fatalf("DefaultMask unexpected output: %q", masked)
	}
	if got := DefaultMask(Match{Kind: KindCNPhone, Text: "（0755）23456789"}); got != "（0755）****6789" {
		t.Fatalf("DefaultMask UTF-8 landline = %q", got)
	}
	if got := DefaultMask(Match{Kind: KindCNPhone, Text: "1234567"}); got != "[REDACTED_PHONE]" {
		t.Fatalf("DefaultMask short phone = %q", got)
	}

	placeholder := Redact(mixed, outMatches, PlaceholderMask)
	if placeholder != "接口[URL]，邮箱[EMAIL]，手机[PHONE]，身份证[ID_CARD]。" {
		t.Fatalf("PlaceholderMask = %q", placeholder)
	}

	// Unsorted/overlapping slice passed to Redact must not mutate input or panic.
	inputMatches := []Match{outMatches[3], outMatches[0], {Kind: KindIPv4, Text: "x", Start: 2, End: 20}, {Kind: KindEmail, Text: "bad", Start: -1, End: 2}}
	origFirst := inputMatches[0]
	_ = Redact(mixed, inputMatches, PlaceholderMask)
	if inputMatches[0] != origFirst {
		t.Fatalf("Redact mutated caller slice")
	}

	// Concurrency
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 100; i++ {
				_, _ = RedactText(mixed, nil)
			}
		}()
	}
	wg.Wait()
}
