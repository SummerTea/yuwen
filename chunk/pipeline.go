package chunk

import "strings"

const (
	defaultCascadeSize    = 512
	defaultCascadeOverlap = 80
)

// CascadeConfig configures the multi-stage hybrid CascadeChunker pipeline.
type CascadeConfig struct {
	Size          int               // target max size per chunk (defaults to 512 if <= 0)
	Overlap       int               // fallback overlap (defaults to 80 when 0, clamped < Size; set < 0 for 0)
	Counter       Counter           // defaults to RuneCounter
	ConvertTables *bool             // convert Markdown tables to KV lines (defaults to true)
	Preprocess    *PreprocessConfig // optional preprocessing before structural detection
	Merge         *MergeConfig      // optional small-chunk merge post-processing
	Filter        *FilterConfig     // optional filter/dedup post-processing
}

// CascadeChunker implements a multi-stage hybrid chunking pipeline:
//  1. Optional preprocessing
//  2. Structural detection: BulletChunker (legal/official) vs MarkdownChunker (headers)
//  3. Markdown table-to-KV linearization inside oversized sections
//  4. Recursive separator descent (paragraphs -> lines -> sentences -> spaces -> runes with overlap)
//  5. Breadcrumb header re-attachment and optional Merge / Filter post-processing
type CascadeChunker struct {
	size          int
	overlap       int
	counter       Counter
	convertTables bool
	preprocess    *PreprocessConfig
	mergeCfg      *MergeConfig
	filterCfg     *FilterConfig
}

// NewCascade creates a CascadeChunker from cfg.
func NewCascade(cfg CascadeConfig) *CascadeChunker {
	size := cfg.Size
	if size <= 0 {
		size = defaultCascadeSize
	}
	overlap := cfg.Overlap
	if overlap == 0 {
		overlap = min(defaultCascadeOverlap, max(size-1, 0))
	} else if overlap < 0 {
		overlap = 0
	} else if overlap >= size {
		overlap = max(size-1, 0)
	}
	convertTables := true
	if cfg.ConvertTables != nil {
		convertTables = *cfg.ConvertTables
	}
	counter := effectiveCounter(cfg.Counter)

	var preCopy *PreprocessConfig
	if cfg.Preprocess != nil {
		cp := *cfg.Preprocess
		preCopy = &cp
	}
	var mergeCopy *MergeConfig
	if cfg.Merge != nil {
		cp := *cfg.Merge
		if cp.Counter == nil {
			cp.Counter = counter
		}
		if cp.TargetSize <= 0 {
			cp.TargetSize = size
		}
		mergeCopy = &cp
	}
	var filterCopy *FilterConfig
	if cfg.Filter != nil {
		cp := *cfg.Filter
		if cp.Counter == nil {
			cp.Counter = counter
		}
		filterCopy = &cp
	}

	return &CascadeChunker{
		size:          size,
		overlap:       overlap,
		counter:       counter,
		convertTables: convertTables,
		preprocess:    preCopy,
		mergeCfg:      mergeCopy,
		filterCfg:     filterCopy,
	}
}

// Chunk runs the full cascade pipeline on text.
func (c *CascadeChunker) Chunk(text string) []Chunk {
	if c.preprocess != nil {
		text = Preprocess(text, *c.preprocess)
	}
	if strings.TrimSpace(text) == "" {
		return nil
	}

	headingCount := CountMarkdownHeadings(text)
	_, bulletMatches, bulletStructured := DetectBulletStyle(text)

	var stage1 []Chunk
	if bulletStructured && bulletMatches >= headingCount {
		stage1 = NewBullet(BulletConfig{Size: c.size, Counter: c.counter}).Chunk(text)
	} else if headingCount > 1 {
		stage1 = NewMarkdown(MarkdownConfig{Size: c.size, OmitHeaders: true, Counter: c.counter}).Chunk(text)
	} else {
		stage1 = []Chunk{makeChunk(0, text, 0, len(text), nil, c.counter)}
	}

	var out []Chunk
	for _, s1 := range stage1 {
		hdrPrefix := ""
		if len(s1.Headers) > 0 {
			hdrPrefix = strings.Join(s1.Headers, "\n") + "\n\n"
		}
		fullInitial := hdrPrefix + s1.Text
		if c.counter.Count(fullInitial) <= c.size && (!c.convertTables || len(ParseMarkdownTables(s1.Text)) == 0) {
			out = append(out, makeChunk(len(out), fullInitial, -1, -1, s1.Headers, c.counter))
			continue
		}

		body := s1.Text
		if c.convertTables {
			body = MarkdownTablesToKV(body)
		}
		if c.counter.Count(hdrPrefix+body) <= c.size {
			out = append(out, makeChunk(len(out), hdrPrefix+body, -1, -1, s1.Headers, c.counter))
			continue
		}

		bodyBudget := c.size
		if hdrPrefix != "" {
			if rem := c.size - c.counter.Count(hdrPrefix); rem >= max(4, c.size/4) {
				bodyBudget = rem
			}
		}
		rec := NewRecursive(RecursiveConfig{
			Size:          bodyBudget,
			Overlap:       min(c.overlap, max(bodyBudget-1, 0)),
			KeepSeparator: true,
			Counter:       c.counter,
		})
		for _, sub := range rec.Chunk(body) {
			combined := hdrPrefix + sub.Text
			if strings.TrimSpace(combined) == "" {
				continue
			}
			out = append(out, makeChunk(len(out), combined, -1, -1, s1.Headers, c.counter))
		}
	}

	if c.mergeCfg != nil {
		out = Merge(out, *c.mergeCfg)
	}
	if c.filterCfg != nil {
		out = Filter(out, *c.filterCfg)
	}
	for i := range out {
		out[i].Index = i
		out[i].Size = c.counter.Count(out[i].Text)
	}
	return out
}
