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

#ifndef SUBAKO_NLP_INT_ENCODING_INT_DECODE_H_
#define SUBAKO_NLP_INT_ENCODING_INT_DECODE_H_

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <utility>

#include "absl/log/log.h"
#include "absl/strings/escaping.h"
#include "absl/strings/string_view.h"
#include "gloop/util/gtl/iterator_range.h"

namespace subako_nlp {

// Decodes value from `input`. Decoded value in `input` is consumed.
bool DecodeVarint32(absl::string_view* input, std::uint32_t* value);
bool DecodeVarint64(absl::string_view* input, std::uint64_t* value);

// Whether the given byte is the last byte of the varint encoding.
inline bool IsVarintTrailByte(std::uint8_t byte) {
  return (byte & (1 << 7)) == 0;
}

inline std::uint32_t DecodeUint24(const std::uint8_t* input) {
  return input[0] | (input[1] << 8) | (input[2] << 16);
}

// Decodes the i-th n-bit integer from the array.
inline std::uint32_t DecodeUintN(const std::uint8_t* input, const std::size_t i,
                                 const std::uint_fast8_t n) {
  // A naive implementation is OK as this is not a bottleneck.
  std::size_t bit_i = n * i;
  std::uint_fast32_t result = 0;
  for (std::uint_fast8_t i = 0; i < n; ++i, ++bit_i)
    result |= ((input[bit_i >> 3] >> (bit_i & 7)) & 1) << (i % 32);
  return result;
}

// Iterator that decodes varint32-with-sentil-bit-encoded array.
// Consumes the given string view as it decodes it.
class Uint32ArrayWithSentinelBitIterator {
 public:
  using iterator_category = std::input_iterator_tag;
  using value_type = uint32_t;
  using reference = value_type;
  using pointer = void;
  using difference_type = std::ptrdiff_t;

  Uint32ArrayWithSentinelBitIterator() : value_(0) {}
  explicit Uint32ArrayWithSentinelBitIterator(absl::string_view input)
      : input_(input) {
    DecodeNext();
  }

  reference operator*() const { return value_; }

  Uint32ArrayWithSentinelBitIterator& operator++() {
    DecodeNext();
    return *this;
  }

  Uint32ArrayWithSentinelBitIterator operator++(int) {
    Uint32ArrayWithSentinelBitIterator result = *this;
    ++(*this);
    return result;
  }

  bool operator==(const Uint32ArrayWithSentinelBitIterator& other) const {
    return input_.data() == other.data();
  }
  [[maybe_unused]] bool operator!=(
      const Uint32ArrayWithSentinelBitIterator& other) const {
    return !(*this == other);
  }

  // Pointer to the end of the currently decoded data.
  const char* data() const { return input_.data(); }

 private:
  void DecodeNext() {
    if (input_.empty()) {
      input_ = {};
      return;
    }
    if (!DecodeVarint32(&input_, &value_)) {
      DLOG(FATAL) << "varint32 decoding failed for 0x"
                  << absl::BytesToHexString(input_);
    }
    const bool last = ((value_ & 1) != 0);
    value_ = value_ >> 1;

    if (last) {
      // Still points to the current string but the next increment will
      // set the pointer to nullptr.
      input_ = input_.substr(0, 0);
    }
  }

  absl::string_view input_;
  std::uint32_t value_;
};

static_assert(std::input_iterator<Uint32ArrayWithSentinelBitIterator>);

// Decodes the array from the input.
inline gtl::iterator_range<Uint32ArrayWithSentinelBitIterator>
DecodeUint32ArrayWithSentinelBit(absl::string_view input) {
  return {Uint32ArrayWithSentinelBitIterator(input),
          Uint32ArrayWithSentinelBitIterator()};
}

// Decodes the array from the input and consumes the decoded part.
template <typename OutputIterator>
void DecodeUint32ArrayWithSentinelBit(absl::string_view* input,
                                      OutputIterator it) {
  Uint32ArrayWithSentinelBitIterator current{*input};
  const Uint32ArrayWithSentinelBitIterator end;
  const char* decoded_end = input->data();
  for (; current != end; ++current) {
    *it++ = *current;
    decoded_end = current.data();
  }
  input->remove_prefix(decoded_end - input->data());
}

// Returns:
// 1. Number of values in the array.
// 2. One-past-the-end index of the end of the array in `data`.
std::pair<std::size_t, std::size_t> FindUint32ArrayWithSentinelBitSizeAndEnd(
    absl::string_view data);

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_INT_ENCODING_INT_DECODE_H_
