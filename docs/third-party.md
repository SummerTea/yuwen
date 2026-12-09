# Third-party components

Components carried over from RAGFlow, with license and verification status.

| Component | Location in RAGFlow | License | Status |
|---|---|---|---|
| RAGFlow | whole repository | Apache License 2.0 | Verified — `LICENSE`, headers read `Copyright 2026 The InfiniFlow Authors` |
| OpenCC | `internal/binding/cpp/opencc/` | Apache License 2.0 | Verified — header reads `Copyright 2010 BYVoid` |
| Snowball stemmer | `internal/binding/cpp/stemmer/` | Apache License 2.0 | Verified — header reads `Copyright(C) 2023 InfiniFlow, Inc.` |
| Darts | `internal/binding/cpp/darts/darts.h` | Unknown | **Unverified** — file carries no license header. Darts 0.32 by Susumu Yata; upstream darts-clone is commonly BSD-2-Clause or LGPL-2.1. Must be confirmed before this file is carried over. |
| WordNet data | `resource/wordnet/` | Princeton WordNet License | **Unverified** — data files are not in the RAGFlow checkout; the license text must be obtained and shipped alongside the data. |
| RE2 | `internal/binding/cpp/re2/` | BSD-3-Clause | **Unverified** — no license file in the vendored directory. |
| PCRE2 | `internal/binding/cpp/pcre2.h` | BSD-3-Clause | **Unverified** — header only, no license text. |

## Required actions before carrying a component over

1. Confirm the license of every row marked **Unverified** and record it here.
2. Ship the full license text of each component under `third_party/<name>/LICENSE`.
3. Keep the original copyright header in every derived source file.
4. Add a modification notice to every file changed from its upstream form.
