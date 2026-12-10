package query

import "errors"

var (
	// ErrNilTokenizer is returned by NewPlanner when PlannerConfig.Tokenizer is nil.
	ErrNilTokenizer = errors.New("yuwen/query: tokenizer is nil")
	// ErrNilCalculator is returned by NewPlanner when PlannerConfig.Calculator is nil.
	ErrNilCalculator = errors.New("yuwen/query: weight calculator is nil")
)
