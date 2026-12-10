// Copyright(C) 2024 InfiniFlow, Inc. All rights reserved.
// Modified by The yuwen Authors (2026): added deterministic auto-POS table
// persistence, unsigned-byte deduplicating DartsTrie::Build, empty-trie guards,
// and read-only Overlay support sharing an immutable base DartsTrie.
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

#pragma once

#include "darts/darts.h"
#include <string>
#include <string_view>
#include <vector>
#include <memory>
#include <cstdint>
#include <map>
#include <unordered_set>

class POSTable
{
public:
    static constexpr int32_t kMaxIndex = 126; // bits 24..30 of positive int32 value

    POSTable();
    explicit POSTable(const std::string& path);

    ~POSTable() = default;

    int32_t Load();
    int32_t LoadExact(const std::string& path);
    int32_t Save(const std::string& path) const;

    const char* GetPOS(int32_t index) const;

    int32_t GetPOSIndex(const std::string& tag) const;
    int32_t GetOrAddPOSIndex(const std::string& tag);

private:
    std::string file_;
    int32_t table_size_{0};
    std::vector<std::string> pos_vec_;
    std::map<std::string, int32_t> pos_map_;
};

using DartsCore = Darts::DoubleArrayImpl<void, void, int, void>;

struct DartsTuple
{
    DartsTuple(const std::string& k, const int& v) : key_(k), value_(v)
    {
    }

    std::string key_;
    int value_;
};

class DartsTrie
{
    std::unique_ptr<DartsCore> darts_;
    std::vector<DartsTuple> buffer_;

    // Read-only overlay fields (non-null base_ when constructed via CreateOverlay).
    const DartsTrie* base_{nullptr};
    std::unique_ptr<DartsTrie> overlay_;
    std::unordered_set<std::string> removed_;

public:
    DartsTrie();

    static DartsTrie* CreateOverlay(const DartsTrie* base,
                                    std::vector<DartsTuple> add_tuples,
                                    std::unordered_set<std::string> removed_keys);

    void Add(const std::string& key, const int& value);

    void Build();

    bool Load(const std::string& file_name);

    bool Save(const std::string& file_name) const;

    bool HasKeysWithPrefix(std::string_view key) const;

    int Traverse(const char* key, std::size_t& node_pos, std::size_t& key_pos, std::size_t length) const;

    int Get(std::string_view key) const;
};
