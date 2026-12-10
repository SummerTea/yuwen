package chunk

import (
	"strings"
)

// TableKVConfig configures how MarkdownTablesToKV formats each table row.
type TableKVConfig struct {
	PairSep         string // separator between header and cell value (defaults to ":")
	FieldSep        string // separator between header:value pairs (defaults to ";")
	RowSep          string // separator between rows (defaults to "\n")
	SkipEmptyValues bool   // omit pairs whose cell value is empty
}

// ParsedTable holds the parsed headers and data rows of a Markdown GFM table.
type ParsedTable struct {
	Headers []string
	Rows    [][]string
}

type detectedTable struct {
	startLine int // inclusive index in lines
	endLine   int // exclusive index in lines
	table     ParsedTable
}

func normalizeTableKVConfig(cfgs []TableKVConfig) TableKVConfig {
	var cfg TableKVConfig
	if len(cfgs) > 0 {
		cfg = cfgs[0]
	}
	if cfg.PairSep == "" {
		cfg.PairSep = ":"
	}
	if cfg.FieldSep == "" {
		cfg.FieldSep = ";"
	}
	if cfg.RowSep == "" {
		cfg.RowSep = "\n"
	}
	return cfg
}

// ParseMarkdownTables parses all GFM pipe tables in text outside fenced code blocks.
func ParseMarkdownTables(text string) []ParsedTable {
	if text == "" {
		return nil
	}
	lines := strings.Split(strings.ReplaceAll(text, "\r\n", "\n"), "\n")
	found := detectMarkdownTables(lines)
	if len(found) == 0 {
		return nil
	}
	out := make([]ParsedTable, len(found))
	for i, dt := range found {
		out[i] = dt.table
	}
	return out
}

// MarkdownTablesToKV rewrites every Markdown GFM table (outside fenced code blocks)
// into linear "Header:Value;Header2:Value2" lines while leaving surrounding prose intact.
func MarkdownTablesToKV(text string, cfg ...TableKVConfig) string {
	if text == "" {
		return ""
	}
	c := normalizeTableKVConfig(cfg)
	normalized := strings.ReplaceAll(text, "\r\n", "\n")
	lines := strings.Split(normalized, "\n")
	tables := detectMarkdownTables(lines)
	if len(tables) == 0 {
		return text
	}

	var out []string
	curLine := 0
	for _, dt := range tables {
		for curLine < dt.startLine {
			out = append(out, lines[curLine])
			curLine++
		}
		kvLines := formatTableKV(dt.table, c)
		if kvLines != "" {
			out = append(out, kvLines)
		}
		curLine = dt.endLine
	}
	for curLine < len(lines) {
		out = append(out, lines[curLine])
		curLine++
	}
	return strings.Join(out, "\n")
}

func formatTableKV(tbl ParsedTable, cfg TableKVConfig) string {
	rows := make([]string, 0, len(tbl.Rows))
	for _, row := range tbl.Rows {
		pairs := make([]string, 0, len(tbl.Headers))
		for colIdx, hdr := range tbl.Headers {
			val := ""
			if colIdx < len(row) {
				val = row[colIdx]
			}
			if cfg.SkipEmptyValues && val == "" {
				continue
			}
			pairs = append(pairs, hdr+cfg.PairSep+val)
		}
		if len(pairs) > 0 {
			rows = append(rows, strings.Join(pairs, cfg.FieldSep))
		}
	}
	return strings.Join(rows, cfg.RowSep)
}

func detectMarkdownTables(lines []string) []detectedTable {
	inCode := make([]bool, len(lines))
	var fs fenceState
	for i, line := range lines {
		inCode[i] = fs.step(line)
	}

	var tables []detectedTable
	for i := 0; i+1 < len(lines); {
		if inCode[i] || inCode[i+1] {
			i++
			continue
		}
		if !hasUnescapedPipe(lines[i]) || !hasUnescapedPipe(lines[i+1]) {
			i++
			continue
		}
		headers := splitTableRow(lines[i])
		aligns := splitTableRow(lines[i+1])
		if len(headers) == 0 || len(aligns) != len(headers) || !isAlignmentRow(aligns) {
			i++
			continue
		}

		end := i + 2
		var rows [][]string
		for end < len(lines) && !inCode[end] && strings.TrimSpace(lines[end]) != "" && hasUnescapedPipe(lines[end]) {
			cells := splitTableRow(lines[end])
			// Stop if we hit a new table alignment row on the next line.
			if end+1 < len(lines) && !inCode[end+1] && hasUnescapedPipe(lines[end+1]) {
				nextAlign := splitTableRow(lines[end+1])
				if len(nextAlign) == len(cells) && isAlignmentRow(nextAlign) {
					break
				}
			}
			row := make([]string, len(headers))
			copy(row, cells)
			rows = append(rows, row)
			end++
		}
		if len(rows) > 0 {
			tables = append(tables, detectedTable{
				startLine: i,
				endLine:   end,
				table:     ParsedTable{Headers: headers, Rows: rows},
			})
			i = end
			continue
		}
		i++
	}
	return tables
}

func hasUnescapedPipe(line string) bool {
	for i := 0; i < len(line); i++ {
		if line[i] == '\\' {
			i++
			continue
		}
		if line[i] == '|' {
			return true
		}
	}
	return false
}

func splitTableRow(line string) []string {
	trimmed := strings.TrimSpace(line)
	if trimmed == "" {
		return nil
	}
	var cells []string
	var cur strings.Builder
	for i := 0; i < len(trimmed); i++ {
		ch := trimmed[i]
		if ch == '\\' && i+1 < len(trimmed) && trimmed[i+1] == '|' {
			cur.WriteByte('|')
			i++
			continue
		}
		if ch == '|' {
			cells = append(cells, strings.TrimSpace(cur.String()))
			cur.Reset()
			continue
		}
		cur.WriteByte(ch)
	}
	cells = append(cells, strings.TrimSpace(cur.String()))

	// Strip leading/trailing empty cells produced by outer pipes (`| a | b |`).
	if strings.HasPrefix(trimmed, "|") && len(cells) > 0 && cells[0] == "" {
		cells = cells[1:]
	}
	if strings.HasSuffix(trimmed, "|") && !strings.HasSuffix(trimmed, `\|`) && len(cells) > 0 && cells[len(cells)-1] == "" {
		cells = cells[:len(cells)-1]
	}
	return cells
}

func isAlignmentRow(cells []string) bool {
	if len(cells) == 0 {
		return false
	}
	for _, cell := range cells {
		c := strings.TrimSpace(cell)
		if c == "" {
			return false
		}
		if c[0] == ':' {
			c = c[1:]
		}
		if len(c) > 0 && c[len(c)-1] == ':' {
			c = c[:len(c)-1]
		}
		if len(c) == 0 {
			return false
		}
		for i := 0; i < len(c); i++ {
			if c[i] != '-' {
				return false
			}
		}
	}
	return true
}
