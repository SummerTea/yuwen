// C API wrapper for RAGAnalyzer
// Modified by The yuwen Authors (2026): removed ThincNER exports and added
// RAGLoadConfig / RAGAnalyzer_CreateAndLoad / RAGAnalyzer_CreateOverlay /
// RAGAnalyzer_FreeString for self-contained Go cgo integration.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef RAG_ANALYZER_C_API_H
#define RAG_ANALYZER_C_API_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// Opaque pointer to RAGAnalyzer.
typedef void* RAGAnalyzerHandle;

// Configuration for explicit resource loading without implicit path search.
typedef struct {
    const char* dict_file;   // Required: path to huqie.txt
    const char* pos_file;    // Optional: path to pos-id.def (NULL/empty to derive)
    const char* cache_file;  // Optional: path to trie cache file (NULL/empty for in-memory)
    const char* wordnet_dir; // Optional: path to wordnet directory (NULL/empty to skip)
    const char* opencc_dir;  // Optional: path to opencc directory (NULL/empty to skip)
} RAGLoadConfig;

// Word entry for dynamic dictionary overlay.
typedef struct {
    const char* word;
    int32_t freq;
    const char* pos;
} RAGWordEntry;

typedef struct {
    char* text;
    uint32_t offset;
    uint32_t end_offset;
} RAGTokenWithPosition;

typedef struct {
    RAGTokenWithPosition* tokens;
    uint32_t count;
} RAGTokenList;

// Create and load a RAGAnalyzer using explicit file/directory paths.
// On error returns NULL and, if err_out != NULL, writes a malloc'd message
// that the caller must free with RAGAnalyzer_FreeString.
RAGAnalyzerHandle RAGAnalyzer_CreateAndLoad(const RAGLoadConfig* cfg, char** err_out);

// Derive an overlay RAGAnalyzer sharing the base's immutable trie & lemmatizer.
// On error returns NULL and, if err_out != NULL, writes a malloc'd message.
RAGAnalyzerHandle RAGAnalyzer_CreateOverlay(
    RAGAnalyzerHandle base,
    const RAGWordEntry* adds,
    size_t add_count,
    const char* const* removes,
    size_t remove_count,
    char** err_out);

void RAGAnalyzer_Destroy(RAGAnalyzerHandle handle);
RAGAnalyzerHandle RAGAnalyzer_Copy(RAGAnalyzerHandle handle);

void RAGAnalyzer_SetFineGrained(RAGAnalyzerHandle handle, bool fine_grained);
void RAGAnalyzer_SetEnablePosition(RAGAnalyzerHandle handle, bool enable_position);
void RAGAnalyzer_SetLanguage(RAGAnalyzerHandle handle, const char* language);

// Returns a malloc'd space-separated token string (caller frees with RAGAnalyzer_FreeString).
char* RAGAnalyzer_Tokenize(RAGAnalyzerHandle handle, const char* text);

// Returns a token list with UTF-8 byte offsets (caller frees with RAGAnalyzer_FreeTokenList).
RAGTokenList* RAGAnalyzer_TokenizeWithPosition(RAGAnalyzerHandle handle, const char* text);
void RAGAnalyzer_FreeTokenList(RAGTokenList* token_list);

const char* RAGToken_GetText(void* token);
uint32_t RAGToken_GetOffset(void* token);
uint32_t RAGToken_GetEndOffset(void* token);

// Fine-grained tokenization on space-separated tokens (caller frees with RAGAnalyzer_FreeString).
char* RAGAnalyzer_FineGrainedTokenize(RAGAnalyzerHandle handle, const char* tokens);

int32_t RAGAnalyzer_GetTermFreq(RAGAnalyzerHandle handle, const char* term);
char* RAGAnalyzer_GetTermTag(RAGAnalyzerHandle handle, const char* term);

void RAGAnalyzer_FreeString(char* ptr);

#ifdef __cplusplus
}
#endif

#endif // RAG_ANALYZER_C_API_H
