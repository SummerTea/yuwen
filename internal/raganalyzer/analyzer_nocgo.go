//go:build !cgo

package raganalyzer

// Handle is a stub when built with CGO_ENABLED=0.
type Handle struct{}

func CreateAndLoad(cfg LoadConfig) (*Handle, error) {
	return nil, ErrCGORequired
}

func (h *Handle) CreateOverlay(adds []WordEntry, removes []string) (*Handle, error) {
	return nil, ErrCGORequired
}

func (h *Handle) Copy() (*Handle, error) {
	return nil, ErrCGORequired
}

func (h *Handle) Close() {}

func (h *Handle) SetLanguage(lang string) {}

func (h *Handle) SetFineGrained(enabled bool) {}

func (h *Handle) SetEnablePosition(enabled bool) {}

func (h *Handle) Tokenize(text string) (string, error) {
	return "", ErrCGORequired
}

func (h *Handle) TokenizeWithPosition(text string) ([]TokenWithPos, error) {
	return nil, ErrCGORequired
}

func (h *Handle) FineGrainedTokenize(joinedTokens string) (string, error) {
	return "", ErrCGORequired
}

func (h *Handle) Freq(term string) int {
	return 0
}

func (h *Handle) Tag(term string) string {
	return ""
}
