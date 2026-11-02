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

#ifndef SUBAKO_NLP_HAMLEX_ENTRY_LIST_DECODER_H_
#define SUBAKO_NLP_HAMLEX_ENTRY_LIST_DECODER_H_

#include <cstddef>
#include <iterator>
#include <optional>
#include <utility>

#include "absl/log/check.h"
#include "absl/strings/string_view.h"
#include "subako_nlp/hamlex/entry_decoder.h"
#include "subako_nlp/hamlex/trie.h"

namespace subako_nlp::hamlex {

// Iterator interface to decode a list of entries.
//
// Can only be used once.
//
// Requires:
// `FieldsDecoderT` is a `FieldsDecoder`
template <typename FieldsDecoderT>
class EntryListDecoder {
 public:
  class Iterator {
   public:
    using iterator_category = std::input_iterator_tag;
    using value_type = EntryDecoder<FieldsDecoderT>;
    using reference = value_type&;
    using pointer = value_type*;
    using difference_type = int;

    Iterator(const Iterator& other) = default;
    Iterator& operator=(const Iterator& other) = default;
    Iterator(Iterator&& other) noexcept = default;
    Iterator& operator=(Iterator&& other) noexcept = default;

    // end iterator
    Iterator() = default;

    // Incrementing the iterator invalidates the returned `EntryDecoder`.
    reference operator*() const {
      DCHECK(!AtEnd()) << "dereferencing past-the-end iterator";
      return entry_decoder_;
    }
    reference operator*() {
      DCHECK(!AtEnd()) << "dereferencing past-the-end iterator";
      return entry_decoder_;
    }
    const value_type* operator->() const {
      DCHECK(!AtEnd()) << "dereferencing past-the-end iterator";
      return &entry_decoder_;
    }
    pointer operator->() {
      DCHECK(!AtEnd()) << "dereferencing past-the-end iterator";
      return &entry_decoder_;
    }

    Iterator& operator++() {
      entry_decoder_.Skip();
      DCHECK(!AtEnd()) << "incrementing past-the-end iterator";
      if (entry_decoder_.data().empty()) {
        entry_decoder_ = {};
      } else {
        entry_decoder_ = EntryDecoder<FieldsDecoderT>(
            &entry_decoder_.fields_decoder(), entry_decoder_.data());
      }
      return *this;
    }

    Iterator operator++(int) {
      auto copy = *this;
      ++(*this);
      return copy;
    }

    bool operator==(const Iterator& other) const {
      return entry_decoder_.data().data() == other.entry_decoder_.data().data();
    }
    [[maybe_unused]] bool operator!=(const Iterator& other) const {
      return !(*this == other);
    }

    bool AtEnd() const { return entry_decoder_.data().data() == nullptr; }

   private:
    // Requires: `fields_decoder` must outlive this `Iterator`
    explicit Iterator(const FieldsDecoderT* fields_decoder,
                      FieldsMask fields_mask, absl::string_view data)
        : entry_decoder_(fields_decoder, fields_mask, data) {}

    EntryDecoder<FieldsDecoderT> entry_decoder_;

    friend class EntryListDecoder<FieldsDecoderT>;
  };

  using value_type = typename Iterator::value_type;
  using iterator = Iterator;
  using const_iterator = Iterator;

  // Requires: `fields_decoder` must outlive the `EntryDecoder`.
  explicit EntryListDecoder(Trie::Id id, const FieldsDecoderT* fields_decoder,
                            absl::string_view data)
      : id_(id),
        fields_decoder_(fields_decoder),
        data_(data),
        fields_mask_(FieldsMask::Decode(data_)) {}

  // Requires: `fields_decoder` must outlive the `EntryDecoder`.
  explicit EntryListDecoder(Trie::Id id, const FieldsDecoderT* fields_decoder,
                            FieldsMask fields_mask, absl::string_view data)
      : id_(id),
        fields_decoder_(fields_decoder),
        data_(data),
        fields_mask_(fields_mask) {}

  // Empty decoder.
  EntryListDecoder()
      : id_(Trie::kInvalidId),
        fields_decoder_(nullptr),
        data_(),
        fields_mask_() {}

  Iterator begin() const {
    return Iterator{fields_decoder_, fields_mask_, data_};
  }
  Iterator end() const { return Iterator{}; }

  Trie::Id id() const { return id_; }

 private:
  Trie::Id id_;
  const FieldsDecoderT* fields_decoder_;
  absl::string_view data_;
  FieldsMask fields_mask_;
};

template <typename FieldsDecoderT>
explicit EntryListDecoder(const FieldsDecoderT* fields_decoder,
                          absl::string_view data)
    -> EntryListDecoder<FieldsDecoderT>;

template <typename FieldsDecoderT>
explicit EntryListDecoder(const FieldsDecoderT* fields_decoder,
                          FieldsMask fields_mask, absl::string_view data)
    -> EntryListDecoder<FieldsDecoderT>;

}  // namespace subako_nlp::hamlex

#endif  // SUBAKO_NLP_HAMLEX_ENTRY_LIST_DECODER_H_
