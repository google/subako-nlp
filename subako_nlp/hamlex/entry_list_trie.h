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

#ifndef SUBAKO_NLP_HAMLEX_ENTRY_LIST_TRIE_H_
#define SUBAKO_NLP_HAMLEX_ENTRY_LIST_TRIE_H_

#include <cstdint>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "subako_nlp/hamlex/entry_list_decoder.h"
#include "subako_nlp/hamlex/entry_list_trie.lite.fbs.h"
#include "subako_nlp/hamlex/list_offsets.h"
#include "subako_nlp/hamlex/trie.h"
#include "subako_nlp/hamlex/trie_map.h"
#include "subako_nlp/int_encoding/int_decode.h"

namespace subako_nlp::hamlex {

// Returns an `EntryListDecoder` for a given trie key ID.
//
// The entry lists are stored in a contiguous span.
//
// The offsets to an entry list for a particular ID are stored in an Elias-Fano
// array.
//
// If a particular entry list data contains only a single varint32, it is
// interpreted as an index of another entry list in the data array. This allows
// for de-duplicating identical entry lists.
//
// Requires:
// `FieldsDecoderT` is a `FieldsDecoder`
template <typename FieldsDecoderT>
class EntryListMapValueDecoder {
 public:
  using value_type = EntryListDecoder<FieldsDecoderT>;

  EntryListDecoder<FieldsDecoderT> Decode(Trie::Id id) const {
    ListOffsets::Span span = offsets_.Get(id);
    absl::string_view data = data_.substr(span.begin, span.size);

    std::uint32_t first_value;
    if (data.empty()) {
      // Empty entry => field mask is zero.
      first_value = 0;
    } else {
      // Check if this is a de-duplicating reference.
      // References are encoded as a single varint32.
      DecodeVarint32(&data, &first_value);
      if (data.empty()) {
        span = offsets_.Get(first_value);
        data = data_.substr(span.begin, span.size);
        DecodeVarint32(&data, &first_value);
      }
    }

    return EntryListDecoder{id, &fields_decoder_, FieldsMask{first_value},
                            data};
  }

  // Requires: All Span arguments outlive this decoder.
  static absl::StatusOr<EntryListMapValueDecoder<FieldsDecoderT>> From(
      FieldsDecoderT&& fields_decoder, absl::string_view data,
      absl::string_view elias_fano_data_offsets) {
    ABSL_ASSIGN_OR_RETURN(auto offsets,
                          ListOffsets::From(elias_fano_data_offsets));

    return EntryListMapValueDecoder(std::move(fields_decoder), data,
                                    std::move(offsets));
  }

  static absl::StatusOr<EntryListMapValueDecoder<FieldsDecoderT>> From(
      const EntryListTrieFb& fb, FieldsDecoderT&& fields_decoder) {
    if (fb.entry_list_data() == nullptr) {
      return absl::InvalidArgumentError(
          "EntryListTrieFb entry_list_data is null");
    }
    if (fb.entry_list_offsets() == nullptr) {
      return absl::InvalidArgumentError(
          "EntryListTrieFb entry_list_offsets is null");
    }
    return From(std::move(fields_decoder),
                absl::string_view(
                    reinterpret_cast<const char*>(fb.entry_list_data()->data()),
                    fb.entry_list_data()->size()),
                absl::string_view(reinterpret_cast<const char*>(
                                      fb.entry_list_offsets()->data()),
                                  fb.entry_list_offsets()->size()));
  }

 private:
  EntryListMapValueDecoder(FieldsDecoderT&& fields_decoder,
                           absl::string_view data, ListOffsets&& offsets)
      : fields_decoder_(std::move(fields_decoder)),
        data_(data),
        offsets_(std::move(offsets)) {}

  FieldsDecoderT fields_decoder_;
  absl::string_view data_;
  ListOffsets offsets_;
};

// A trie map with string keys and EntryList values.
template <typename FieldsDecoderT>
class EntryListTrie : public TrieMap<EntryListMapValueDecoder<FieldsDecoderT>> {
  using Base = TrieMap<EntryListMapValueDecoder<FieldsDecoderT>>;

 public:
  using typename Base::const_iterator;
  using typename Base::iterator;
  using typename Base::key_type;
  using typename Base::mapped_type;
  using typename Base::value_type;

  using Base::Base;

  // The underlying storage of `trie_data`, `entry_list_data`, and
  // `entry_list_offsets_data` must outlive the resulting `EntryListTrie`.
  //
  // Note: Trie validation covers the header, section bounds, and config flags
  // checked by `marisa::Trie::map`; it does not deeply validate internal
  // bitvector or cache invariants against adversarial inputs.
  //
  // Complexity: O(num_trie_levels) time and O(num_trie_levels) extra space
  // (essentially O(1) in key count); maps Marisa trie metadata and parses the
  // Elias-Fano header without scanning offsets or entry-list payloads.
  static absl::StatusOr<EntryListTrie<FieldsDecoderT>> From(
      absl::Span<const std::uint8_t> trie_data, FieldsDecoderT&& fields_decoder,
      absl::string_view entry_list_data,
      absl::string_view entry_list_offsets_data) {
    ABSL_ASSIGN_OR_RETURN(Trie trie, Trie::From(trie_data));
    ABSL_ASSIGN_OR_RETURN(auto value_decoder,
                          EntryListMapValueDecoder<FieldsDecoderT>::From(
                              std::move(fields_decoder), entry_list_data,
                              entry_list_offsets_data));
    return EntryListTrie<FieldsDecoderT>(std::move(trie),
                                         std::move(value_decoder));
  }

  // The underlying storage of `fb` must outlive the resulting `EntryListTrie`.
  //
  // Note: Trie validation covers the header, section bounds, and config flags
  // checked by `marisa::Trie::map`; it does not deeply validate internal
  // bitvector or cache invariants against adversarial inputs.
  //
  // Complexity: O(num_trie_levels) time and O(num_trie_levels) extra space
  // (essentially O(1) in key count); checks vector pointers for null, maps
  // Marisa trie metadata, and parses the Elias-Fano header without scanning
  // offsets or entry-list payloads.
  static absl::StatusOr<EntryListTrie<FieldsDecoderT>> From(
      const EntryListTrieFb& fb, FieldsDecoderT&& fields_decoder) {
    ABSL_ASSIGN_OR_RETURN(Trie trie, Trie::From(fb.trie_data()));
    ABSL_ASSIGN_OR_RETURN(auto value_decoder,
                          EntryListMapValueDecoder<FieldsDecoderT>::From(
                              fb, std::move(fields_decoder)));
    return EntryListTrie<FieldsDecoderT>(std::move(trie),
                                         std::move(value_decoder));
  }
};

}  // namespace subako_nlp::hamlex

#endif  // SUBAKO_NLP_HAMLEX_ENTRY_LIST_TRIE_H_
