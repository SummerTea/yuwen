// Package chunk provides pure-Go document chunking primitives and pipelines:
//
//   - Text preprocessing (newline cleanup, line-whitespace trimming, soft-wrap merging)
//   - Basic chunkers: Length, Sentence, Paragraph, Delimiter, Recursive
//   - Structured chunkers: MarkdownHeader, Bullet (Chinese legal/official & English legal)
//   - Markdown table parsing & key-value linearization (MarkdownTablesToKV)
//   - Post-processing: Merge and Filter
//   - Cascade hybrid pipeline combining structural detection, table linearization,
//     recursive fallback, and post-processing
//
// Length accounting interacts with arbitrary tokenizers (including *count.*
// counters) through the single-method Counter interface, defaulting to Unicode
// rune counting.
package chunk
