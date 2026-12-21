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

#ifndef SUBAKO_NLP_HAMLEX_ENTRY_DECODER_H_
#define SUBAKO_NLP_HAMLEX_ENTRY_DECODER_H_

#include <cstdint>
#include <iterator>
#include <type_traits>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "subako_nlp/hamlex/field_decoder.h"
#include "subako_nlp/hamlex/field_id.h"
#include "subako_nlp/hamlex/fields_mask.h"

namespace subako_nlp::hamlex {

// Iterator interface to decode all fields in an entry.
//
// Can only be used once.
//
// Requires:
// `FieldsDecoderT` is a `FieldsDecoder`
template <typename FieldsDecoderT>
class EntryDecoder {
 public:
  class Iterator {
   public:
    using iterator_category = std::input_iterator_tag;
    using value_type = absl::StatusOr<typename FieldsDecoderT::value_type>;
    using pointer = value_type*;
    using reference = value_type&;
    using difference_type = int;

    Iterator(const Iterator&) = default;
    Iterator& operator=(const Iterator&) = default;
    Iterator(Iterator&&) noexcept = default;
    Iterator& operator=(Iterator&&) noexcept = default;

    value_type& operator*() { return entry_decoder_->value_; }
    value_type* operator->() { return &entry_decoder_->value_; }

    Iterator& operator++() {
      if (!entry_decoder_->DecodeNext()) entry_decoder_ = nullptr;
      return *this;
    }

    // A wrapper for `value_type`, used to support `*it++`.
    class ValueProxy {
     public:
      explicit ValueProxy(value_type&& value) : value_(std::move(value)) {}
      value_type& operator*() { return value_; }
      value_type* operator->() { return &value_; }

     private:
      value_type value_;
    };

    ValueProxy operator++(int) {
      ValueProxy result{std::move(*entry_decoder_->value_)};
      ++(*this);
      return result;
    }

    bool operator==(const Iterator& other) const {
      return entry_decoder_ == other.entry_decoder_;
    }
    [[maybe_unused]] bool operator!=(const Iterator& other) const {
      return !(*this == other);
    }

   private:
    // Requires: all arguments outlive this `Iterator`
    explicit Iterator(EntryDecoder* entry_decoder)
        : entry_decoder_(entry_decoder) {}

    // end iterator
    Iterator() noexcept : entry_decoder_(nullptr) {}

    EntryDecoder* entry_decoder_;

    friend class EntryDecoder<FieldsDecoderT>;
  };

  using value_type = typename Iterator::value_type;
  using iterator = Iterator;
  using const_iterator = Iterator;

  // Requires: `fields_decoder` must outlive the `EntryDecoder`.
  explicit EntryDecoder(const FieldsDecoderT* fields_decoder,
                        FieldsMask fields_mask, absl::string_view data)
      : fields_decoder_(fields_decoder),
        data_(data),
        fields_mask_(fields_mask) {
    DecodeFirst();
  }

  // Requires: `fields_decoder` must outlive the `EntryDecoder`.
  explicit EntryDecoder(const FieldsDecoderT* fields_decoder,
                        absl::string_view data)
      : fields_decoder_(fields_decoder), data_(data) {
    fields_mask_ = FieldsMask::Decode(data_);
    DecodeFirst();
  }

  EntryDecoder() : fields_decoder_(nullptr), fields_mask_() {}

  EntryDecoder(const EntryDecoder<FieldsDecoderT>&) = default;
  EntryDecoder& operator=(const EntryDecoder<FieldsDecoderT>&) = default;

  Iterator begin() { return AtEnd() ? end() : Iterator(this); }
  Iterator end() const { return Iterator{}; }

  // Whether this entry has a field with the given ID.
  // Only valid before decoding.
  bool HasField(FieldId id) const { return fields_mask_.HasId(id); }

  void Skip() {
    if (AtEnd()) return;
    while (DecodeNext()) {
    }
  }

  const FieldsDecoderT& fields_decoder() const { return *fields_decoder_; }

  // Returns the remaining yet-to-be-decoded data.
  absl::string_view data() const { return data_; }

 private:
  void DecodeFirst() {
    if (!AtEnd()) {
      value_ = fields_decoder_->Decode(fields_mask_.CurrentId(), data_);
    }
  }

  bool DecodeNext() {
    const FieldId nextId = fields_mask_.NextId();
    if (nextId == kInvalidFieldId) return false;
    value_ = fields_decoder_->Decode(nextId, data_);
    return true;
  }

  bool AtEnd() const { return fields_mask_.CurrentId() == kInvalidFieldId; }

  const FieldsDecoderT* fields_decoder_;
  absl::string_view data_;
  FieldsMask fields_mask_;
  value_type value_;

  friend class Iterator;
};

}  // namespace subako_nlp::hamlex

#endif  // SUBAKO_NLP_HAMLEX_ENTRY_DECODER_H_
