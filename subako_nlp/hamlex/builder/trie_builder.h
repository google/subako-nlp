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

#ifndef SUBAKO_NLP_HAMLEX_BUILDER_TRIE_BUILDER_H_
#define SUBAKO_NLP_HAMLEX_BUILDER_TRIE_BUILDER_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <string>
#include <utility>

#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "flatbuffers/flatbuffers.h"
#include "flatbuffers/vector.h"
#include "marisa/base.h"
#include "marisa/keyset.h"
#include "subako_nlp/hamlex/builder/aligned_data.h"

namespace subako_nlp::hamlex {

// Trie data (built by `TrieBuilder`).
class TrieBuilderResult {
 public:
  // Encoded Marisa trie data. The pointer is guaranteed to be 8-byte aligned.
  absl::Span<const std::uint8_t> data() const { return trie_data_.data(); }

  flatbuffers::Offset<flatbuffers::Vector<uint8_t>> ToFlatBuffer(
      flatbuffers::FlatBufferBuilder& fbb) const;

  // Index in the trie of the key that was added at the given position.
  std::uint32_t id(std::uint32_t added_position) const {
    return (*keyset_)[added_position].id();
  }

  // The key that was added at the given position.
  absl::string_view key(std::uint32_t added_position) const {
    return (*keyset_)[added_position].str();
  }

  // Number of (non-unique) keys in the trie.
  std::size_t size() const { return keyset_->size(); }

  // Number of unique keys in the trie.
  std::size_t unique_size() const;

 private:
  static constexpr std::align_val_t kAlignment{8};

  TrieBuilderResult(AlignedData<kAlignment>&& trie_data,
                    std::unique_ptr<marisa::Keyset> keyset)
      : trie_data_(std::move(trie_data)), keyset_(std::move(keyset)) {}

  AlignedData<kAlignment> trie_data_;
  std::unique_ptr<marisa::Keyset> keyset_;

  friend class TrieBuilder;
};

// Builds data for a `hamlex::Trie` (a set of strings represented as a Trie).
class TrieBuilder {
 public:
  explicit TrieBuilder(int options = MARISA_LABEL_ORDER | MARISA_TINY_CACHE)
      : options_(options) {}
  void Add(absl::string_view value) { keyset_->push_back(value); }
  TrieBuilderResult Build() &&;

  // Tries to build a trie with each of the given option set and returns the
  // smallest result.
  static TrieBuilderResult BuildWithSmallestsOptions(
      absl::Span<const absl::string_view> keys,
      absl::Span<const int> option_sets);
  static TrieBuilderResult BuildWithSmallestsOptions(
      absl::Span<const std::string> keys, absl::Span<const int> option_sets);

 private:
  int options_;
  std::unique_ptr<marisa::Keyset> keyset_ = std::make_unique<marisa::Keyset>();
};

}  // namespace subako_nlp::hamlex

#endif  // SUBAKO_NLP_HAMLEX_BUILDER_TRIE_BUILDER_H_
