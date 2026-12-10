package tokenize

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/SummerTea/yuwen/internal/raganalyzer"
)

const defaultLanguage = "English"

type baseRef struct {
	mu     sync.Mutex
	handle *raganalyzer.Handle
	refs   atomic.Int64
}

func newBaseRef(handle *raganalyzer.Handle) *baseRef {
	b := &baseRef{handle: handle}
	b.refs.Store(1)
	return b
}

func (b *baseRef) retain() {
	b.refs.Add(1)
}

func (b *baseRef) release() {
	if b.refs.Add(-1) == 0 {
		b.handle.Close()
	}
}

// Segmenter tokenizes Chinese and multilingual text using RAGFlow's huqie
// double-array analyzer.
//
// Concurrency: a Segmenter is immutable after New (or WithOverlay) and safe for
// concurrent use by multiple goroutines. Returned slices are owned by the
// caller and never reused by the Segmenter.
type Segmenter struct {
	base        *baseRef
	ownerMu     sync.Mutex
	ownerHandle *raganalyzer.Handle
	isOverlay   bool
	overlay     Overlay
	defaultLang string

	poolSize int
	poolMu   sync.Mutex
	poolCond *sync.Cond
	pool     []*raganalyzer.Handle
	created  int

	refs   atomic.Int64
	closed atomic.Bool
}

// New constructs a Segmenter from explicit configuration and dictionary paths.
func New(cfg Config) (*Segmenter, error) {
	loadCfg, err := resolveLoadConfig(cfg)
	if err != nil {
		return nil, err
	}

	rootHandle, err := raganalyzer.CreateAndLoad(loadCfg)
	if err != nil {
		return nil, fmt.Errorf("%w: %w", ErrBadDict, err)
	}

	defaultLang := strings.TrimSpace(cfg.Language)
	if defaultLang == "" {
		defaultLang = defaultLanguage
	}
	poolSize := cfg.PoolSize
	if poolSize <= 0 {
		poolSize = max(2, runtime.NumCPU()*2)
	}

	base := newBaseRef(rootHandle)
	baseSeg, err := newSegmenterFromHandle(base, rootHandle, false, Overlay{}, defaultLang, poolSize)
	if err != nil {
		base.release()
		return nil, err
	}

	if len(cfg.Overlay.Add) == 0 && len(cfg.Overlay.Remove) == 0 {
		return baseSeg, nil
	}

	overlaySeg, ovErr := baseSeg.WithOverlay(cfg.Overlay)
	_ = baseSeg.Close()
	if ovErr != nil {
		return nil, ovErr
	}
	return overlaySeg, nil
}

func newSegmenterFromHandle(
	base *baseRef,
	ownerHandle *raganalyzer.Handle,
	isOverlay bool,
	overlay Overlay,
	defaultLang string,
	poolSize int,
) (*Segmenter, error) {
	s := &Segmenter{
		base:        base,
		ownerHandle: ownerHandle,
		isOverlay:   isOverlay,
		overlay:     cloneOverlay(overlay),
		defaultLang: defaultLang,
		poolSize:    poolSize,
	}
	s.poolCond = sync.NewCond(&s.poolMu)
	s.refs.Store(1)

	// Pre-warm one worker so Copy() failures surface at construction time and
	// the first call pays no allocation cost.
	w, err := ownerHandle.Copy()
	if err != nil {
		return nil, fmt.Errorf("%w: %w", ErrBadDict, err)
	}
	if defaultLang != defaultLanguage {
		w.SetLanguage(defaultLang)
	}
	s.pool = append(s.pool, w)
	s.created = 1
	return s, nil
}

// WithOverlay derives a new Segmenter sharing the base double-array trie and
// lemmatizer, applying ov on top of the receiver's existing overlay (if any).
// Calling Close on either the parent or the derived Segmenter does not affect
// the other.
func (s *Segmenter) WithOverlay(ov Overlay) (*Segmenter, error) {
	if s == nil || !s.acquire() {
		return nil, ErrClosed
	}
	defer s.release()

	merged, err := mergeOverlay(s.overlay, ov)
	if err != nil {
		return nil, err
	}

	cAdds := make([]raganalyzer.WordEntry, len(merged.Add))
	for i, e := range merged.Add {
		cAdds[i] = raganalyzer.WordEntry{
			Word: e.Word,
			Freq: e.Freq,
			POS:  e.POS,
		}
	}

	s.base.mu.Lock()
	overlayHandle, err := s.base.handle.CreateOverlay(cAdds, merged.Remove)
	s.base.mu.Unlock()
	if err != nil {
		return nil, fmt.Errorf("%w: %w", ErrInvalidOverlay, err)
	}

	s.base.retain()
	seg, err := newSegmenterFromHandle(s.base, overlayHandle, true, merged, s.defaultLang, s.poolSize)
	if err != nil {
		overlayHandle.Close()
		s.base.release()
		return nil, err
	}
	return seg, nil
}

// Close marks the Segmenter closed and releases its C++ resources once all
// in-flight operations complete. Close is safe to call concurrently and more
// than once.
func (s *Segmenter) Close() error {
	if s == nil {
		return nil
	}
	if s.closed.Swap(true) {
		return nil
	}
	s.release()
	return nil
}

// Segment tokenizes text and returns tokens with UTF-8 byte offsets, POS tags,
// and dictionary frequencies using the configured default language.
func (s *Segmenter) Segment(text string) []Token {
	return s.SegmentWithLanguage(text, s.defaultLang)
}

// SegmentWithLanguage tokenizes text using the specified Snowball stemmer
// language (e.g. "English", "Dutch", "German", "Russian", "Slovak", "Czech").
func (s *Segmenter) SegmentWithLanguage(text, language string) []Token {
	if text == "" || s == nil || !s.acquire() {
		return nil
	}
	defer s.release()

	w, err := s.checkout()
	if err != nil {
		return nil
	}
	lang := normalizeLang(language, s.defaultLang)
	if lang != s.defaultLang {
		w.SetLanguage(lang)
		defer func() {
			w.SetLanguage(s.defaultLang)
			s.checkin(w)
		}()
	} else {
		defer s.checkin(w)
	}

	sanitized := sanitizeNUL(text)
	raw, err := w.TokenizeWithPosition(sanitized)
	if err != nil || len(raw) == 0 {
		return nil
	}

	type meta struct {
		pos  string
		freq int
	}
	cache := make(map[string]meta, len(raw))
	out := make([]Token, len(raw))
	for i, tk := range raw {
		m, ok := cache[tk.Text]
		if !ok {
			m = meta{
				pos:  w.Tag(tk.Text),
				freq: w.Freq(tk.Text),
			}
			cache[tk.Text] = m
		}
		out[i] = Token{
			Text:  tk.Text,
			Start: tk.Start,
			End:   tk.End,
			POS:   m.pos,
			Freq:  m.freq,
		}
	}
	return out
}

// SegmentStrings tokenizes text and returns the resulting token strings without
// offset or metadata lookup overhead.
func (s *Segmenter) SegmentStrings(text string) []string {
	return s.SegmentStringsWithLanguage(text, s.defaultLang)
}

// SegmentStringsWithLanguage tokenizes text into token strings using the
// specified stemmer language.
func (s *Segmenter) SegmentStringsWithLanguage(text, language string) []string {
	if text == "" || s == nil || !s.acquire() {
		return nil
	}
	defer s.release()

	w, err := s.checkout()
	if err != nil {
		return nil
	}
	lang := normalizeLang(language, s.defaultLang)
	if lang != s.defaultLang {
		w.SetLanguage(lang)
		defer func() {
			w.SetLanguage(s.defaultLang)
			s.checkin(w)
		}()
	} else {
		defer s.checkin(w)
	}

	out, err := w.Tokenize(sanitizeNUL(text))
	if err != nil || out == "" {
		return nil
	}
	return strings.Fields(out)
}

// FineGrained decomposes pre-tokenized tokens into finer-grained sub-tokens.
func (s *Segmenter) FineGrained(tokens []string) []string {
	return s.FineGrainedWithLanguage(tokens, s.defaultLang)
}

// FineGrainedWithLanguage decomposes pre-tokenized tokens using the specified
// stemmer language for English normalization.
func (s *Segmenter) FineGrainedWithLanguage(tokens []string, language string) []string {
	if len(tokens) == 0 || s == nil || !s.acquire() {
		return nil
	}
	defer s.release()

	joined := sanitizeNUL(strings.Join(tokens, " "))
	if strings.TrimSpace(joined) == "" {
		return nil
	}

	w, err := s.checkout()
	if err != nil {
		return nil
	}
	lang := normalizeLang(language, s.defaultLang)
	if lang != s.defaultLang {
		w.SetLanguage(lang)
		defer func() {
			w.SetLanguage(s.defaultLang)
			s.checkin(w)
		}()
	} else {
		defer s.checkin(w)
	}

	out, err := w.FineGrainedTokenize(joined)
	if err != nil || out == "" {
		return nil
	}
	return strings.Fields(out)
}

// FineGrainedText segments text and applies fine-grained decomposition.
func (s *Segmenter) FineGrainedText(text string) []string {
	tks := s.SegmentStrings(text)
	if len(tks) == 0 {
		return nil
	}
	return s.FineGrained(tks)
}

// Lookup returns the dictionary frequency and POS tag for term, and reports
// whether term exists in the active dictionary (base plus overlay).
func (s *Segmenter) Lookup(term string) (freq int, pos string, ok bool) {
	if term == "" || strings.IndexByte(term, 0) >= 0 || s == nil || !s.acquire() {
		return 0, "", false
	}
	defer s.release()

	w, err := s.checkout()
	if err != nil {
		return 0, "", false
	}
	defer s.checkin(w)

	freq = w.Freq(term)
	pos = w.Tag(term)
	return freq, pos, freq > 0 || pos != ""
}

// Freq returns the dictionary frequency of term, or 0 if absent.
func (s *Segmenter) Freq(term string) int {
	freq, _, _ := s.Lookup(term)
	return freq
}

// Tag returns the dictionary POS tag of term, or "" if absent.
func (s *Segmenter) Tag(term string) string {
	_, pos, _ := s.Lookup(term)
	return pos
}

func (s *Segmenter) acquire() bool {
	for {
		cur := s.refs.Load()
		if cur <= 0 {
			return false
		}
		if s.refs.CompareAndSwap(cur, cur+1) {
			return true
		}
	}
}

func (s *Segmenter) release() {
	if s.refs.Add(-1) == 0 {
		s.destroy()
	}
}

func (s *Segmenter) checkout() (*raganalyzer.Handle, error) {
	s.poolMu.Lock()
	for {
		if n := len(s.pool); n > 0 {
			w := s.pool[n-1]
			s.pool = s.pool[:n-1]
			s.poolMu.Unlock()
			return w, nil
		}
		if s.created < s.poolSize {
			s.created++
			s.poolMu.Unlock()

			s.ownerMu.Lock()
			w, err := s.ownerHandle.Copy()
			s.ownerMu.Unlock()
			if err != nil {
				s.poolMu.Lock()
				s.created--
				s.poolCond.Signal()
				s.poolMu.Unlock()
				return nil, err
			}
			if s.defaultLang != defaultLanguage {
				w.SetLanguage(s.defaultLang)
			}
			return w, nil
		}
		s.poolCond.Wait()
	}
}

func (s *Segmenter) checkin(w *raganalyzer.Handle) {
	s.poolMu.Lock()
	s.pool = append(s.pool, w)
	s.poolCond.Signal()
	s.poolMu.Unlock()
}

func (s *Segmenter) destroy() {
	s.poolMu.Lock()
	workers := s.pool
	s.pool = nil
	s.poolMu.Unlock()

	for _, w := range workers {
		w.Close()
	}
	if s.isOverlay {
		s.ownerHandle.Close()
	}
	s.base.release()
}

func resolveLoadConfig(cfg Config) (raganalyzer.LoadConfig, error) {
	if cfg.DictPath == "" {
		return raganalyzer.LoadConfig{}, ErrNoDict
	}

	info, err := os.Stat(cfg.DictPath)
	if err != nil {
		return raganalyzer.LoadConfig{}, fmt.Errorf("%w: %w", ErrBadDict, err)
	}

	out := raganalyzer.LoadConfig{
		POSFile:    cfg.POSPath,
		CacheFile:  cfg.CachePath,
		WordNetDir: cfg.WordNetDir,
		OpenCCDir:  cfg.OpenCCDir,
	}

	if !info.IsDir() {
		out.DictFile = cfg.DictPath
	} else {
		candidates := []string{
			filepath.Join(cfg.DictPath, "rag", "huqie.txt"),
			filepath.Join(cfg.DictPath, "huqie.txt"),
		}
		for _, p := range candidates {
			if fi, err := os.Stat(p); err == nil && !fi.IsDir() {
				out.DictFile = p
				break
			}
		}
		if out.DictFile == "" {
			return raganalyzer.LoadConfig{}, fmt.Errorf("%w: huqie.txt not found inside %s", ErrBadDict, cfg.DictPath)
		}

		if out.POSFile == "" {
			for _, p := range []string{
				filepath.Join(cfg.DictPath, "rag", "pos-id.def"),
				filepath.Join(cfg.DictPath, "pos-id.def"),
			} {
				if fi, err := os.Stat(p); err == nil && !fi.IsDir() {
					out.POSFile = p
					break
				}
			}
		}
		if out.WordNetDir == "" {
			p := filepath.Join(cfg.DictPath, "wordnet")
			if fi, err := os.Stat(p); err == nil && fi.IsDir() {
				out.WordNetDir = p
			}
		}
		if out.OpenCCDir == "" {
			p := filepath.Join(cfg.DictPath, "opencc")
			if fi, err := os.Stat(p); err == nil && fi.IsDir() {
				out.OpenCCDir = p
			}
		}
	}

	if out.POSFile != "" {
		if fi, err := os.Stat(out.POSFile); err != nil || fi.IsDir() {
			return raganalyzer.LoadConfig{}, fmt.Errorf("%w: invalid POSPath %q", ErrBadDict, out.POSFile)
		}
	}
	if out.WordNetDir != "" {
		if fi, err := os.Stat(out.WordNetDir); err != nil || !fi.IsDir() {
			return raganalyzer.LoadConfig{}, fmt.Errorf("%w: invalid WordNetDir %q", ErrBadDict, out.WordNetDir)
		}
	}
	if out.OpenCCDir != "" {
		if fi, err := os.Stat(out.OpenCCDir); err != nil || !fi.IsDir() {
			return raganalyzer.LoadConfig{}, fmt.Errorf("%w: invalid OpenCCDir %q", ErrBadDict, out.OpenCCDir)
		}
	}
	return out, nil
}

func mergeOverlay(base, next Overlay) (Overlay, error) {
	adds := next.Add
	if next.NormalizeFreq && len(adds) > 0 {
		adds = NormalizeWordFreq(adds, 1, 1_000_000)
	}

	for _, w := range adds {
		if w.Word == "" || strings.IndexByte(w.Word, 0) >= 0 || w.Freq <= 0 ||
			strings.IndexByte(w.POS, 0) >= 0 || strings.ContainsAny(w.POS, "\r\n") {
			return Overlay{}, fmt.Errorf("%w: bad word entry %q", ErrInvalidOverlay, w.Word)
		}
	}
	for _, r := range next.Remove {
		if strings.IndexByte(r, 0) >= 0 {
			return Overlay{}, fmt.Errorf("%w: NUL byte in remove word", ErrInvalidOverlay)
		}
	}

	addMap := make(map[string]WordEntry, len(base.Add)+len(adds))
	var addOrder []string
	for _, w := range base.Add {
		k := strings.ToLower(w.Word)
		if _, ok := addMap[k]; !ok {
			addOrder = append(addOrder, k)
		}
		addMap[k] = w
	}

	removeMap := make(map[string]string, len(base.Remove)+len(next.Remove))
	var removeOrder []string
	for _, r := range base.Remove {
		if r == "" {
			continue
		}
		k := strings.ToLower(r)
		if _, ok := removeMap[k]; !ok {
			removeOrder = append(removeOrder, k)
		}
		removeMap[k] = r
	}

	for _, r := range next.Remove {
		if r == "" {
			continue
		}
		k := strings.ToLower(r)
		delete(addMap, k)
		if _, ok := removeMap[k]; !ok {
			removeOrder = append(removeOrder, k)
		}
		removeMap[k] = r
	}

	for _, w := range adds {
		k := strings.ToLower(w.Word)
		delete(removeMap, k)
		if _, ok := addMap[k]; !ok {
			addOrder = append(addOrder, k)
		}
		addMap[k] = w
	}

	out := Overlay{}
	for _, k := range addOrder {
		if w, ok := addMap[k]; ok {
			out.Add = append(out.Add, w)
		}
	}
	for _, k := range removeOrder {
		if r, ok := removeMap[k]; ok {
			out.Remove = append(out.Remove, r)
		}
	}
	return out, nil
}

func cloneOverlay(ov Overlay) Overlay {
	out := Overlay{NormalizeFreq: ov.NormalizeFreq}
	if len(ov.Add) > 0 {
		out.Add = make([]WordEntry, len(ov.Add))
		copy(out.Add, ov.Add)
	}
	if len(ov.Remove) > 0 {
		out.Remove = make([]string, len(ov.Remove))
		copy(out.Remove, ov.Remove)
	}
	return out
}

func normalizeLang(lang, fallback string) string {
	trimmed := strings.TrimSpace(lang)
	if trimmed == "" {
		return fallback
	}
	return trimmed
}

func sanitizeNUL(s string) string {
	if strings.IndexByte(s, 0) < 0 {
		return s
	}
	return strings.ReplaceAll(s, "\x00", " ")
}
