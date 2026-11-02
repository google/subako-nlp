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

#ifndef SUBAKO_NLP_HAMLEX_BUILDER_ENTRY_LIST_TRIE_BUILDER_H_
#define SUBAKO_NLP_HAMLEX_BUILDER_ENTRY_LIST_TRIE_BUILDER_H_

#include <cstddef>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "flatbuffers/flatbuffers.h"
#include "gloop/strings/ostringstream.h"
#include "marisa/iostream.h"
#include "marisa/keyset.h"
#include "marisa/trie.h"
#include "subako_nlp/hamlex/builder/aligned_data.h"
#include "subako_nlp/hamlex/builder/field_encoder.h"
#include "subako_nlp/hamlex/builder/list_offsets_builder.h"
#include "subako_nlp/hamlex/builder/trie_builder.h"
#include "subako_nlp/hamlex/entry_list_trie.lite.fbs.h"
#include "subako_nlp/int_encoding/int_encode.h"

namespace subako_nlp::hamlex {

// Entry list trie data (built by `EntryListTrieBuilder`).
class EntryListTrieBuilderResult {
 public:
  const TrieBuilderResult& trie() const { return *trie_builder_result_; }

  // Encoded entry list data.
  absl::string_view entry_list_data() const { return entry_list_data_; }

  // Elias-Fano encoded offsets into the entry list data.
  absl::string_view entry_list_offsets() const {
    return entry_list_offsets_.data();
  }

  flatbuffers::Offset<EntryListTrieFb> ToFlatBuffer(
      flatbuffers::FlatBufferBuilder& fbb) const;

 private:
  const TrieBuilderResult* trie_builder_result_;
  std::string entry_list_data_;
  ListOffsetsBuilderResult entry_list_offsets_;

  // `trie_builder_result` must outlive this class.
  EntryListTrieBuilderResult(const TrieBuilderResult* trie_builder_result,
                             std::string&& entry_list_data,
                             ListOffsetsBuilderResult&& entry_list_offsets)
      : trie_builder_result_(std::move(trie_builder_result)),
        entry_list_data_(std::move(entry_list_data)),
        entry_list_offsets_(std::move(entry_list_offsets)) {}

  template <typename... FieldEncoders>
  friend class EntryListTrieBuilder;
};

template <typename... FieldEncoders>
class EntryListEncoder {
 public:
  [[nodiscard]] EntryEncoder<FieldEncoders...> AddEntry() {
    return EntryEncoder<FieldEncoders...>(fields_encoder_, out_);
  }

  bool IsSingleEmptyEntry() const {
    return out_->size() == original_len_ + 1 && out_->back() == '\0';
  }

  ~EntryListEncoder() {
    // Encode a single empty entry as an empty string.
    // Otherwise it would be encoded as \0, which is interpreted as
    // a reference to the first entry list.
    if (IsSingleEmptyEntry()) {
      out_->pop_back();
    }
  }

 private:
  // `fields_encoder` and `out` must not be nullptr and must outlive this
  // `EntryListEncoder`.
  explicit EntryListEncoder(
      const FieldsEncoder<FieldEncoders...>* fields_encoder, std::string* out)
      : fields_encoder_(fields_encoder),
        out_(out),
        original_len_(out_->size()) {}

  const FieldsEncoder<FieldEncoders...>* fields_encoder_;
  std::string* out_;
  std::size_t original_len_;

  template <typename... FieldEncoders2>
  friend class EntryListTrieBuilder;
};

template <typename... FieldEncoders>
class EntryListTrieBuilder {
 public:
  // `trie_builder_result` must outlive this class.
  explicit EntryListTrieBuilder(
      const TrieBuilderResult* trie_builder_result,
      FieldsEncoder<FieldEncoders...>&& fields_encoder)
      : trie_builder_result_(trie_builder_result),
        fields_encoder_(std::move(fields_encoder)) {}

  [[nodiscard]] EntryListEncoder<FieldEncoders...> Add() {
    return EntryListEncoder<FieldEncoders...>(&fields_encoder_,
                                              &entry_lists_.emplace_back());
  }

  EntryListTrieBuilderResult Build(std::size_t* num_duplicates = nullptr) && {
    // Re-order the entry lists according to the constructed trie IDs.
    std::vector<std::string> entry_lists;
    entry_lists.resize(entry_lists_.size());
    for (std::size_t i = 0; i < trie_builder_result_->size(); ++i) {
      entry_lists[trie_builder_result_->id(i)] = std::move(entry_lists_[i]);
    }

    // Replace duplicate entry lists with references.
    if (num_duplicates != nullptr) *num_duplicates = 0;
    absl::flat_hash_map<std::string, int> seen;
    for (std::size_t i = 0; i < entry_lists.size(); ++i) {
      std::string& entry_list = entry_lists[i];
      if (entry_list.empty()) continue;
      if (const auto it = seen.find(entry_list); it != seen.end()) {
        std::string varint;
        EncodeVarint32(&varint, it->second);
        if (varint.size() < entry_list.size()) {
          entry_list.clear();
          entry_list.append(varint);
        }
        if (num_duplicates != nullptr) ++(*num_duplicates);
      } else {
        seen.emplace(entry_list, i);
      }
    }

    return EntryListTrieBuilderResult(trie_builder_result_,
                                      absl::StrJoin(entry_lists, ""),
                                      BuildListOffsetsFromStrings(entry_lists));
  }

 private:
  const TrieBuilderResult* trie_builder_result_;
  const FieldsEncoder<FieldEncoders...> fields_encoder_;
  std::vector<std::string> entry_lists_;
};

template <typename... FieldEncoders>
EntryListTrieBuilder(FieldsEncoder<FieldEncoders...>&& fields_encoder)
    -> EntryListTrieBuilder<FieldEncoders...>;

}  // namespace subako_nlp::hamlex

#endif  // SUBAKO_NLP_HAMLEX_BUILDER_ENTRY_LIST_TRIE_BUILDER_H_
