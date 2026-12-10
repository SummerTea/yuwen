package chunk

import (
	"math"
	"regexp"
	"strings"
)

// BulletStyle selects the hierarchical outline rule set for BulletChunker.
type BulletStyle string

const (
	// BulletAuto detects the dominant bullet/article pattern from the input.
	BulletAuto BulletStyle = ""
	// BulletOfficial matches Chinese government/official document outlines.
	BulletOfficial BulletStyle = "official"
	// BulletChineseLegal matches Chinese statutory/legal clauses (编/篇/章/节/条/款/项).
	BulletChineseLegal BulletStyle = "chinese_legal"
	// BulletEnglishLegal matches English legal headings (PART/Chapter/Section/Article).
	BulletEnglishLegal BulletStyle = "english_legal"
)

const defaultBulletSize = 512

var bulletPatterns = map[BulletStyle][]*regexp.Regexp{
	BulletEnglishLegal: {
		regexp.MustCompile(`^\*{0,2}PART (?:ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE|TEN)\b`),
		regexp.MustCompile(`^\*{0,2}Chapter (?:I+V?|VI*|XI|IX|X)\b`),
		regexp.MustCompile(`^\*{0,2}Section [0-9]+\b`),
		regexp.MustCompile(`^\*{0,2}Article [0-9]+\b`),
	},
	BulletChineseLegal: {
		regexp.MustCompile(`^\*{0,2}第[零一二三四五六七八九十百0-9]+(?:分?编|部分)`),
		regexp.MustCompile(`^\*{0,2}第[零一二三四五六七八九十百0-9]+篇`),
		regexp.MustCompile(`^\*{0,2}第[零一二三四五六七八九十百0-9]+章`),
		regexp.MustCompile(`^\*{0,2}第[零一二三四五六七八九十百0-9]+节`),
		regexp.MustCompile(`^\*{0,2}第[零一二三四五六七八九十百0-9]+条`),
		regexp.MustCompile(`^\*{0,2}第[零一二三四五六七八九十百0-9]+款`),
		regexp.MustCompile(`^\*{0,2}第[零一二三四五六七八九十百0-9]+项`),
		regexp.MustCompile(`^\*{0,2}[(（][零一二三四五六七八九十百]+[)）]`),
		regexp.MustCompile(`^\*{0,2}[零一二三四五六七八九十百]+[ 、]`),
	},
	BulletOfficial: {
		regexp.MustCompile(`^\*{0,2}第[零一二三四五六七八九十百0-9]+编`),
		regexp.MustCompile(`^\*{0,2}第[零一二三四五六七八九十百0-9]+章`),
		regexp.MustCompile(`^\*{0,2}第[零一二三四五六七八九十百0-9]+节`),
		regexp.MustCompile(`^\*{0,2}第[零一二三四五六七八九十百0-9]+条`),
		regexp.MustCompile(`^\*{0,2}第[零一二三四五六七八九十百0-9]+款`),
		regexp.MustCompile(`^\*{0,2}第[零一二三四五六七八九十百0-9]+项`),
		regexp.MustCompile(`^\*{0,2}[一二三四五六七八九十百]+[、．]`),
		regexp.MustCompile(`^\*{0,2}[（(][一二三四五六七八九十百]+[）)]`),
		regexp.MustCompile(`^\*{0,2}[0-9]+[、．]`),
		regexp.MustCompile(`^\*{0,2}[（(][0-9]+[）)]`),
		regexp.MustCompile(`^\*{0,2}[①②③④⑤⑥⑦⑧⑨⑩]`),
	},
}

var notBulletPatterns = []*regexp.Regexp{
	regexp.MustCompile(`^\*{0,2}0`),
	regexp.MustCompile(`^\*{0,2}[0-9]+ +[0-9~个只-]`),
	regexp.MustCompile(`^\*{0,2}[0-9]+\.{2,}`),
}

func isNotBullet(line string) bool {
	for _, re := range notBulletPatterns {
		if re.MatchString(line) {
			return true
		}
	}
	return false
}

// DetectBulletStyle classifies whether text is structured with hierarchical
// legal or official bullet headings and returns the best-matching BulletStyle,
// matched line count, and structured verdict.
func DetectBulletStyle(text string) (style BulletStyle, matchedLines int, structured bool) {
	if strings.TrimSpace(text) == "" {
		return "", 0, false
	}
	lines := strings.Split(strings.ReplaceAll(text, "\r\n", "\n"), "\n")
	totalLines := len(lines)

	var minLines int
	switch {
	case totalLines <= 5:
		minLines = 2
	case totalLines <= 20:
		minLines = max(2, int(math.Ceil(float64(totalLines)*0.3)))
	default:
		minLines = max(3, int(math.Ceil(float64(totalLines)*0.05)))
	}

	candidates := []BulletStyle{BulletChineseLegal, BulletOfficial, BulletEnglishLegal}
	bestStyle := BulletOfficial
	bestCount := -1

	for _, st := range candidates {
		pats := bulletPatterns[st]
		var fs fenceState
		cnt := 0
		for _, line := range lines {
			if fs.step(line) {
				continue
			}
			cleaned := strings.TrimSpace(stripNonPrintable(line))
			if cleaned == "" || isNotBullet(cleaned) {
				continue
			}
			for _, pat := range pats {
				if pat.MatchString(cleaned) {
					cnt++
					break
				}
			}
		}
		if cnt > bestCount {
			bestCount = cnt
			bestStyle = st
		}
	}
	if bestCount < 0 {
		bestCount = 0
	}
	return bestStyle, bestCount, bestCount >= minLines
}

// BulletConfig configures BulletChunker.
type BulletConfig struct {
	Size    int         // target max size per chunk (defaults to 512 if <= 0)
	Style   BulletStyle // defaults to BulletAuto
	Counter Counter     // defaults to RuneCounter
}

// BulletChunker splits legal and official documents along hierarchical clause
// and bullet levels, merging sibling sections that fit within Size.
type BulletChunker struct {
	size    int
	style   BulletStyle
	counter Counter
}

// NewBullet creates a BulletChunker with cfg.
func NewBullet(cfg BulletConfig) *BulletChunker {
	size := cfg.Size
	if size <= 0 {
		size = defaultBulletSize
	}
	return &BulletChunker{
		size:    size,
		style:   cfg.Style,
		counter: effectiveCounter(cfg.Counter),
	}
}

// Chunk splits text into bullet/clause chunks.
func (c *BulletChunker) Chunk(text string) []Chunk {
	if strings.TrimSpace(text) == "" {
		return nil
	}
	style := c.style
	if style == BulletAuto {
		detected, _, ok := DetectBulletStyle(text)
		if !ok {
			return []Chunk{makeChunk(0, text, 0, len(text), nil, c.counter)}
		}
		style = detected
	}
	pats, ok := bulletPatterns[style]
	if !ok {
		return []Chunk{makeChunk(0, text, 0, len(text), nil, c.counter)}
	}

	var sections []string
	c.chunkLevel(text, pats, 0, &sections)

	out := make([]Chunk, 0, len(sections))
	for _, s := range sections {
		if strings.TrimSpace(s) == "" {
			continue
		}
		out = append(out, makeChunk(len(out), s, -1, -1, nil, c.counter))
	}
	return out
}

func (c *BulletChunker) chunkLevel(text string, pats []*regexp.Regexp, level int, out *[]string) {
	if strings.TrimSpace(text) == "" {
		return
	}
	if level >= len(pats) {
		*out = append(*out, text)
		return
	}
	data := splitBulletText(text, pats[level])
	if len(data) <= 1 {
		c.chunkLevel(text, pats, level+1, out)
		return
	}

	var cur []string
	flushCur := func() {
		if len(cur) == 0 {
			return
		}
		*out = append(*out, strings.Join(cur, "\n\n"))
		cur = nil
	}
	for _, item := range data {
		if strings.TrimSpace(item) == "" {
			continue
		}
		if c.counter.Count(item) > c.size {
			flushCur()
			if level+1 < len(pats) {
				c.chunkLevel(item, pats, level+1, out)
			} else {
				*out = append(*out, item)
			}
			continue
		}
		cand := item
		if len(cur) > 0 {
			cand = strings.Join(cur, "\n\n") + "\n\n" + item
		}
		if c.counter.Count(cand) <= c.size {
			cur = append(cur, item)
		} else {
			flushCur()
			cur = []string{item}
		}
	}
	flushCur()
}

func splitBulletText(text string, pat *regexp.Regexp) []string {
	lines := strings.Split(text, "\n")
	var out []string
	var cur []string
	var fs fenceState

	for _, line := range lines {
		if !fs.step(line) {
			cleaned := strings.TrimSpace(stripNonPrintable(line))
			if cleaned != "" && !isNotBullet(cleaned) && pat.MatchString(cleaned) {
				if len(cur) > 0 {
					out = append(out, strings.Join(cur, "\n"))
				}
				cur = []string{line}
				continue
			}
		}
		cur = append(cur, line)
	}
	if len(cur) > 0 {
		out = append(out, strings.Join(cur, "\n"))
	}
	return out
}
