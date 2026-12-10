// C API implementation for RAGAnalyzer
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

#include "rag_analyzer_c_api.h"
#include "rag_analyzer.h"
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

char* DupCString(const std::string& s) {
    char* out = static_cast<char*>(std::malloc(s.size() + 1));
    if (out != nullptr) {
        std::memcpy(out, s.c_str(), s.size() + 1);
    }
    return out;
}

void SetErr(char** err_out, const std::string& msg) {
    if (err_out != nullptr) {
        *err_out = DupCString(msg);
    }
}

} // namespace

extern "C" {

RAGAnalyzerHandle RAGAnalyzer_CreateAndLoad(const RAGLoadConfig* cfg, char** err_out) {
    if (err_out != nullptr) {
        *err_out = nullptr;
    }
    if (cfg == nullptr || cfg->dict_file == nullptr || cfg->dict_file[0] == '\0') {
        SetErr(err_out, "dictionary file path is empty");
        return nullptr;
    }

    try {
        auto analyzer = std::make_unique<RAGAnalyzer>();
        RAGAnalyzer::LoadOptions opts;
        opts.dict_file = cfg->dict_file;
        if (cfg->pos_file != nullptr) opts.pos_file = cfg->pos_file;
        if (cfg->cache_file != nullptr) opts.cache_file = cfg->cache_file;
        if (cfg->wordnet_dir != nullptr) opts.wordnet_dir = cfg->wordnet_dir;
        if (cfg->opencc_dir != nullptr) opts.opencc_dir = cfg->opencc_dir;

        std::string err;
        if (analyzer->LoadWithOptions(opts, err) != 0) {
            SetErr(err_out, err.empty() ? "failed to load analyzer" : err);
            return nullptr;
        }
        return static_cast<RAGAnalyzerHandle>(analyzer.release());
    } catch (const std::exception& e) {
        SetErr(err_out, e.what());
        return nullptr;
    } catch (...) {
        SetErr(err_out, "unknown error while loading analyzer");
        return nullptr;
    }
}

RAGAnalyzerHandle RAGAnalyzer_CreateOverlay(
    RAGAnalyzerHandle base,
    const RAGWordEntry* adds,
    size_t add_count,
    const char* const* removes,
    size_t remove_count,
    char** err_out) {
    if (err_out != nullptr) {
        *err_out = nullptr;
    }
    if (base == nullptr) {
        SetErr(err_out, "base analyzer handle is null");
        return nullptr;
    }

    try {
        const RAGAnalyzer* base_analyzer = static_cast<const RAGAnalyzer*>(base);
        std::vector<RAGAnalyzer::OverlayWord> add_vec;
        add_vec.reserve(add_count);
        for (size_t i = 0; i < add_count; ++i) {
            RAGAnalyzer::OverlayWord w;
            if (adds[i].word != nullptr) w.word = adds[i].word;
            w.freq = adds[i].freq;
            if (adds[i].pos != nullptr) w.pos = adds[i].pos;
            add_vec.push_back(std::move(w));
        }

        std::vector<std::string> remove_vec;
        remove_vec.reserve(remove_count);
        for (size_t i = 0; i < remove_count; ++i) {
            if (removes[i] != nullptr && removes[i][0] != '\0') {
                remove_vec.emplace_back(removes[i]);
            }
        }

        std::string err;
        RAGAnalyzer* overlay = base_analyzer->CreateOverlay(add_vec, remove_vec, err);
        if (overlay == nullptr) {
            SetErr(err_out, err.empty() ? "failed to create overlay analyzer" : err);
            return nullptr;
        }
        return static_cast<RAGAnalyzerHandle>(overlay);
    } catch (const std::exception& e) {
        SetErr(err_out, e.what());
        return nullptr;
    } catch (...) {
        SetErr(err_out, "unknown error while creating overlay analyzer");
        return nullptr;
    }
}

void RAGAnalyzer_Destroy(RAGAnalyzerHandle handle) {
    if (handle != nullptr) {
        delete static_cast<RAGAnalyzer*>(handle);
    }
}

RAGAnalyzerHandle RAGAnalyzer_Copy(RAGAnalyzerHandle handle) {
    if (handle == nullptr) {
        return nullptr;
    }
    try {
        const RAGAnalyzer* original = static_cast<const RAGAnalyzer*>(handle);
        return static_cast<RAGAnalyzerHandle>(new RAGAnalyzer(*original));
    } catch (...) {
        return nullptr;
    }
}

void RAGAnalyzer_SetFineGrained(RAGAnalyzerHandle handle, bool fine_grained) {
    if (handle == nullptr) return;
    static_cast<RAGAnalyzer*>(handle)->SetFineGrained(fine_grained);
}

void RAGAnalyzer_SetEnablePosition(RAGAnalyzerHandle handle, bool enable_position) {
    if (handle == nullptr) return;
    static_cast<RAGAnalyzer*>(handle)->SetEnablePosition(enable_position);
}

void RAGAnalyzer_SetLanguage(RAGAnalyzerHandle handle, const char* language) {
    if (handle == nullptr || language == nullptr) return;
    try {
        static_cast<RAGAnalyzer*>(handle)->SetLanguage(std::string(language));
    } catch (...) {
    }
}

char* RAGAnalyzer_Tokenize(RAGAnalyzerHandle handle, const char* text) {
    if (handle == nullptr || text == nullptr) {
        return nullptr;
    }
    try {
        RAGAnalyzer* analyzer = static_cast<RAGAnalyzer*>(handle);
        std::string result = analyzer->Tokenize(std::string(text));
        return DupCString(result);
    } catch (...) {
        return nullptr;
    }
}

RAGTokenList* RAGAnalyzer_TokenizeWithPosition(RAGAnalyzerHandle handle, const char* text) {
    if (handle == nullptr || text == nullptr) {
        return nullptr;
    }

    RAGAnalyzer* analyzer = static_cast<RAGAnalyzer*>(handle);
    std::vector<std::string> tokens;
    std::vector<std::pair<unsigned, unsigned>> positions;

    try {
        auto result = analyzer->TokenizeWithPosition(std::string(text));
        tokens = std::move(result.first);
        positions = std::move(result.second);
        if (analyzer->fine_grained_ && !tokens.empty()) {
            std::string joined_tokens;
            for (size_t i = 0; i < tokens.size(); ++i) {
                if (i > 0) joined_tokens += ' ';
                joined_tokens += tokens[i];
            }
            std::vector<std::string> fine_tokens;
            std::vector<std::pair<unsigned, unsigned>> fine_positions;
            analyzer->FineGrainedTokenizeWithPosition(joined_tokens, positions, fine_tokens, fine_positions);
            tokens = std::move(fine_tokens);
            positions = std::move(fine_positions);
        }
    } catch (...) {
        return nullptr;
    }

    RAGTokenList* token_list = static_cast<RAGTokenList*>(std::malloc(sizeof(RAGTokenList)));
    if (token_list == nullptr) {
        return nullptr;
    }

    token_list->tokens = nullptr;
    token_list->count = static_cast<uint32_t>(tokens.size());
    if (tokens.empty()) {
        return token_list;
    }

    token_list->tokens = static_cast<RAGTokenWithPosition*>(
        std::malloc(sizeof(RAGTokenWithPosition) * tokens.size()));
    if (token_list->tokens == nullptr) {
        std::free(token_list);
        return nullptr;
    }

    for (size_t i = 0; i < tokens.size(); ++i) {
        token_list->tokens[i].text = DupCString(tokens[i]);
        if (i < positions.size()) {
            token_list->tokens[i].offset = positions[i].first;
            token_list->tokens[i].end_offset = positions[i].second;
        } else {
            token_list->tokens[i].offset = 0;
            token_list->tokens[i].end_offset = 0;
        }
    }
    return token_list;
}

void RAGAnalyzer_FreeTokenList(RAGTokenList* token_list) {
    if (token_list == nullptr) {
        return;
    }
    if (token_list->tokens != nullptr) {
        for (uint32_t i = 0; i < token_list->count; ++i) {
            if (token_list->tokens[i].text != nullptr) {
                std::free(token_list->tokens[i].text);
            }
        }
        std::free(token_list->tokens);
    }
    std::free(token_list);
}

const char* RAGToken_GetText(void* token) {
    if (token == nullptr) return nullptr;
    return static_cast<RAGTokenWithPosition*>(token)->text;
}

uint32_t RAGToken_GetOffset(void* token) {
    if (token == nullptr) return 0;
    return static_cast<RAGTokenWithPosition*>(token)->offset;
}

uint32_t RAGToken_GetEndOffset(void* token) {
    if (token == nullptr) return 0;
    return static_cast<RAGTokenWithPosition*>(token)->end_offset;
}

char* RAGAnalyzer_FineGrainedTokenize(RAGAnalyzerHandle handle, const char* tokens) {
    if (handle == nullptr || tokens == nullptr) {
        return nullptr;
    }
    try {
        RAGAnalyzer* analyzer = static_cast<RAGAnalyzer*>(handle);
        std::vector<std::string> result;
        analyzer->FineGrainedTokenize(std::string(tokens), result);

        std::string result_str;
        for (size_t i = 0; i < result.size(); ++i) {
            if (i > 0) result_str += ' ';
            result_str += result[i];
        }
        return DupCString(result_str);
    } catch (...) {
        return nullptr;
    }
}

int32_t RAGAnalyzer_GetTermFreq(RAGAnalyzerHandle handle, const char* term) {
    if (handle == nullptr || term == nullptr) {
        return 0;
    }
    try {
        return static_cast<RAGAnalyzer*>(handle)->Freq(term);
    } catch (...) {
        return 0;
    }
}

char* RAGAnalyzer_GetTermTag(RAGAnalyzerHandle handle, const char* term) {
    if (handle == nullptr || term == nullptr) {
        return nullptr;
    }
    try {
        std::string tag_result = static_cast<RAGAnalyzer*>(handle)->Tag(term);
        if (tag_result.empty()) {
            return nullptr;
        }
        return DupCString(tag_result);
    } catch (...) {
        return nullptr;
    }
}

void RAGAnalyzer_FreeString(char* ptr) {
    if (ptr != nullptr) {
        std::free(ptr);
    }
}

} // extern "C"
