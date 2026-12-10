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

#include "dart_trie.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace {

int32_t DecodeSigned24Freq(int32_t value) {
    uint32_t v1 = static_cast<uint32_t>(value) & 0xFFFFFFu;
    if (v1 & (1u << 23)) {
        v1 &= 0x7FFFFFu;
        return -static_cast<int32_t>(v1);
    }
    return static_cast<int32_t>(v1);
}

uint32_t DecodePOSIndex(int32_t value) {
    return (static_cast<uint32_t>(value) >> 24) & 0xFFu;
}

bool LessUnsignedBytes(const std::string& a, const std::string& b) {
    const std::size_t min_len = std::min(a.size(), b.size());
    if (min_len > 0) {
        const int cmp = std::memcmp(a.data(), b.data(), min_len);
        if (cmp != 0) {
            return cmp < 0;
        }
    }
    return a.size() < b.size();
}

} // namespace

POSTable::POSTable() : table_size_(1), pos_vec_{""} {
}

POSTable::POSTable(const std::string& file_name) : file_(file_name) {
}

int32_t POSTable::Load() {
    std::ifstream from(file_);
    if (!from.good()) {
        return -1;
    }

    pos_map_.clear();
    pos_vec_.clear();
    table_size_ = 0;

    std::string line;
    int32_t index = 0;

    while (getline(from, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        pos_map_[line] = index;
    }

    for (auto& x : pos_map_) {
        if (index > kMaxIndex) {
            return -2;
        }
        x.second = index++;
        pos_vec_.push_back(x.first);
    }
    table_size_ = static_cast<int32_t>(pos_vec_.size());
    return 0;
}

int32_t POSTable::LoadExact(const std::string& path) {
    std::ifstream from(path);
    if (!from.good()) {
        return -1;
    }

    pos_map_.clear();
    pos_vec_.clear();
    table_size_ = 0;

    std::string line;
    while (getline(from, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        const int32_t idx = static_cast<int32_t>(pos_vec_.size());
        if (idx > kMaxIndex) {
            return -2;
        }
        pos_vec_.push_back(line);
        if (!line.empty()) {
            pos_map_[line] = idx;
        }
    }
    if (pos_vec_.empty()) {
        pos_vec_.push_back("");
    }
    table_size_ = static_cast<int32_t>(pos_vec_.size());
    return 0;
}

int32_t POSTable::Save(const std::string& path) const {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.good()) {
        return -1;
    }
    for (const auto& tag : pos_vec_) {
        out << tag << '\n';
    }
    out.flush();
    return out.good() ? 0 : -1;
}

const char* POSTable::GetPOS(int32_t index) const {
    if (index < 0 || index >= table_size_) {
        return "";
    }
    return pos_vec_[index].c_str();
}

int32_t POSTable::GetPOSIndex(const std::string& tag) const {
    auto it = pos_map_.find(tag);
    if (it != pos_map_.end()) {
        return it->second;
    }
    return -1;
}

int32_t POSTable::GetOrAddPOSIndex(const std::string& tag) {
    if (tag.empty()) {
        return 0;
    }
    auto it = pos_map_.find(tag);
    if (it != pos_map_.end()) {
        return it->second;
    }
    if (pos_vec_.empty()) {
        pos_vec_.push_back("");
    }
    const int32_t idx = static_cast<int32_t>(pos_vec_.size());
    if (idx > kMaxIndex) {
        return -1;
    }
    pos_vec_.push_back(tag);
    pos_map_[tag] = idx;
    table_size_ = static_cast<int32_t>(pos_vec_.size());
    return idx;
}

DartsTrie::DartsTrie() : darts_{std::make_unique<DartsCore>()} {
}

DartsTrie* DartsTrie::CreateOverlay(const DartsTrie* base,
                                    std::vector<DartsTuple> add_tuples,
                                    std::unordered_set<std::string> removed_keys) {
    auto* t = new DartsTrie();
    t->base_ = base;
    t->removed_ = std::move(removed_keys);
    if (!add_tuples.empty()) {
        t->overlay_ = std::make_unique<DartsTrie>();
        t->overlay_->buffer_ = std::move(add_tuples);
        t->overlay_->Build();
    }
    return t;
}

void DartsTrie::Add(const std::string& key, const int& value) {
    buffer_.emplace_back(key, value);
}

void DartsTrie::Build() {
    // Drop invalid empty or NUL-containing keys before sorting/building.
    buffer_.erase(
        std::remove_if(buffer_.begin(), buffer_.end(), [](const DartsTuple& t) {
            return t.key_.empty() || t.key_.find('\0') != std::string::npos || t.value_ < 0;
        }),
        buffer_.end());

    if (buffer_.empty()) {
        darts_ = std::make_unique<DartsCore>();
        return;
    }

    std::sort(buffer_.begin(), buffer_.end(), [](const DartsTuple& l, const DartsTuple& r) {
        return LessUnsignedBytes(l.key_, r.key_);
    });

    // Deduplicate identical keys, keeping the entry with higher decoded frequency
    // (tie-breaking on non-zero POS tag).
    std::vector<DartsTuple> deduped;
    deduped.reserve(buffer_.size());
    for (const auto& item : buffer_) {
        if (deduped.empty() || deduped.back().key_ != item.key_) {
            deduped.push_back(item);
            continue;
        }
        DartsTuple& prev = deduped.back();
        const int32_t prev_f = DecodeSigned24Freq(prev.value_);
        const int32_t cur_f = DecodeSigned24Freq(item.value_);
        if (cur_f > prev_f || (cur_f == prev_f && DecodePOSIndex(prev.value_) == 0 && DecodePOSIndex(item.value_) != 0)) {
            prev.value_ = item.value_;
        }
    }

    std::vector<const char*> keys;
    std::vector<std::size_t> lengths;
    std::vector<int> values;
    keys.reserve(deduped.size());
    lengths.reserve(deduped.size());
    values.reserve(deduped.size());

    for (const auto& o : deduped) {
        keys.push_back(o.key_.c_str());
        lengths.push_back(o.key_.size());
        values.push_back(o.value_);
    }
    darts_ = std::make_unique<DartsCore>();
    darts_->build(keys.size(), keys.data(), lengths.data(), values.data(), nullptr);
    buffer_.clear();
}

bool DartsTrie::Load(const std::string& file_name) {
    darts_ = std::make_unique<DartsCore>();
    if (darts_->open(file_name.c_str()) != 0 || darts_->size() == 0) {
        darts_ = std::make_unique<DartsCore>();
        return false;
    }
    return true;
}

bool DartsTrie::Save(const std::string& file_name) const {
    if (!darts_ || darts_->size() == 0) {
        return false;
    }
    return darts_->save(file_name.c_str()) == 0;
}

constexpr std::string_view empty_null_terminated_sv = "";

bool DartsTrie::HasKeysWithPrefix(std::string_view key) const {
    if (base_ != nullptr) {
        if (overlay_ && overlay_->HasKeysWithPrefix(key)) {
            return true;
        }
        return base_->HasKeysWithPrefix(key);
    }
    if (!darts_ || darts_->size() == 0 || key.empty()) {
        return false;
    }
    std::size_t id = 0;
    std::size_t key_pos = 0;
    const auto result = darts_->traverse(key.data(), id, key_pos, key.size());
    return result != -2;
}

int DartsTrie::Traverse(const char* key, std::size_t& node_pos, std::size_t& key_pos, const std::size_t length) const {
    if (base_ != nullptr) {
        std::string_view sv(key, length);
        key_pos = length;
        const int v = Get(sv);
        if (v >= 0) {
            return v;
        }
        return HasKeysWithPrefix(sv) ? -1 : -2;
    }
    if (!darts_ || darts_->size() == 0) {
        return -2;
    }
    if (length == 0) {
        return -1;
    }
    return darts_->traverse(key, node_pos, key_pos, length);
}

int DartsTrie::Get(std::string_view key) const {
    if (base_ != nullptr) {
        if (overlay_) {
            const int v = overlay_->Get(key);
            if (v >= 0) {
                return v;
            }
        }
        if (!removed_.empty() && removed_.find(std::string(key)) != removed_.end()) {
            return -1;
        }
        return base_->Get(key);
    }
    if (!darts_ || darts_->size() == 0) {
        return -1;
    }
    if (key.empty()) [[unlikely]] {
        key = empty_null_terminated_sv;
    }
    return darts_->exactMatchSearch<DartsCore::value_type>(key.data(), key.size());
}
