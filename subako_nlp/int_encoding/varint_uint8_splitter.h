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

#ifndef SUBAKO_NLP_INT_ENCODING_VARINT_UINT8_SPLITTER_H_
#define SUBAKO_NLP_INT_ENCODING_VARINT_UINT8_SPLITTER_H_

#include <cstddef>
#include <cstdint>
#include <iterator>

#include "absl/log/check.h"
#include "absl/strings/string_view.h"
#include "subako_nlp/int_encoding/int_decode.h"

namespace subako_nlp {

// Finds the byte index of the given symbol in a varint-encoded array.
// This is more efficient than decoding the entire array.
// Requires: symbol < 127
inline absl::string_view::size_type FindUint8InVarintArray(
    absl::string_view encoded, uint8_t symbol) {
  DCHECK_LT(symbol, 127);
  uint8_t prev = 0;
  for (size_t i = 0; i < encoded.size(); ++i) {
    const char c = encoded[i];
    const auto byte = static_cast<uint8_t>(c);
    if (IsVarintTrailByte(prev) && byte == symbol) return i;
    prev = byte;
  }
  return absl::string_view::npos;
}

// Splits a string of varint-encoded values by a uint8_t values.
// This is more efficient than decoding the entire string.
class VarintUint8Splitter {
 public:
  class Iterator {
   public:
    using iterator_category = std::input_iterator_tag;
    using value_type = absl::string_view;
    using reference = value_type;
    using pointer = void;
    using difference_type = std::ptrdiff_t;

    Iterator(std::uint8_t value, absl::string_view data)
        : value_(value), rest_(data) {
      Advance();
    }
    Iterator() = default;

    reference operator*() const { return current_; }

    Iterator& operator++() {
      Advance();
      return *this;
    }

    Iterator operator++(int) {
      Iterator result = *this;
      ++(*this);
      return result;
    }

    bool operator==(const Iterator& other) const {
      return current_.data() == other.current_.data();
    }
    [[maybe_unused]] bool operator!=(const Iterator& other) const {
      return !(*this == other);
    }

   private:
    void Advance() {
      if (rest_.data() == nullptr) {
        current_ = {};
        return;
      }
      absl::string_view::size_type pos = FindUint8InVarintArray(rest_, value_);
      if (pos != absl::string_view::npos) {
        current_ = rest_.substr(0, pos);
        rest_.remove_prefix(pos + 1);
      } else {
        current_ = rest_;
        rest_ = {};
      }
    }

    std::uint8_t value_;
    absl::string_view current_;
    absl::string_view rest_;
  };

  using value_type = Iterator::value_type;

  // Requires: value < 127
  VarintUint8Splitter(absl::string_view data, std::uint8_t value)
      : value_(value), data_(data) {
    DCHECK_LT(value, 127);
  }

  Iterator begin() const { return Iterator{value_, data_}; }
  Iterator end() const { return Iterator{}; }

 private:
  std::uint8_t value_;
  absl::string_view data_;
};

static_assert(std::input_iterator<VarintUint8Splitter::Iterator>);

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_INT_ENCODING_VARINT_UINT8_SPLITTER_H_
