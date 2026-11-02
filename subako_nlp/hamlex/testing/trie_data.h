// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef SUBAKO_NLP_HAMLEX_TESTING_TRIE_DATA_H_
#define SUBAKO_NLP_HAMLEX_TESTING_TRIE_DATA_H_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <new>
#include <string>
#include <utility>

#include "absl/container/flat_hash_map.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "gloop/util/gtl/unique_array.h"

namespace subako_nlp::hamlex_testing {

class TrieData {
  static constexpr std::align_val_t kAlignment{8};

  struct AlignedDeleter {
    void operator()(std::uint8_t* ptr) const {
      ::operator delete[](ptr, kAlignment);
    }
  };

 public:
  explicit TrieData(absl::string_view str)
      : data_(new (kAlignment) std::uint8_t[str.size()], str.size()),
        size_(str.size()) {
    std::memcpy(data_.data(), str.data(), str.size());
  }

  absl::Span<const std::uint8_t> data() const {
    return absl::MakeConstSpan(data_.data(), size_);
  }

 private:
  gtl::UniqueArray<std::uint8_t, AlignedDeleter> data_;
  std::size_t size_;
};

class TrieDataWithIdMapping : public TrieData {
 public:
  TrieDataWithIdMapping(
      absl::string_view str,
      absl::flat_hash_map<std::string, std::uint32_t> key_to_id)
      : TrieData(str), key_to_id_(std::move(key_to_id)) {}

  std::uint32_t id(absl::string_view key) const { return key_to_id_.at(key); }

 private:
  absl::flat_hash_map<std::string, std::uint32_t> key_to_id_;
};

// Builds the trie data for the given set of keys.
TrieData BuildTrieData(std::initializer_list<absl::string_view> keys);

// Builds the trie data for the given set of keys and makes separate key->id
// lookup available for it.
TrieDataWithIdMapping BuildTrieDataWithIdMapping(
    std::initializer_list<absl::string_view> keys);

}  // namespace subako_nlp::hamlex_testing

#endif  // SUBAKO_NLP_HAMLEX_TESTING_TRIE_DATA_H_
