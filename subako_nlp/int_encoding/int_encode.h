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

#ifndef SUBAKO_NLP_INT_ENCODING_INT_ENCODE_H_
#define SUBAKO_NLP_INT_ENCODING_INT_ENCODE_H_

#include <cstddef>
#include <cstdint>
#include <string>

#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"

namespace subako_nlp {

// Appends encoded value to `dst`.
void EncodeVarint32(std::string* dst, std::uint32_t value);
void EncodeVarint64(std::string* dst, std::uint64_t value);

inline void EncodeUint24(std::uint8_t* dst, std::uint32_t value) {
  CHECK_LE(value, 0xffffff);
  *dst++ = static_cast<std::uint8_t>(value);
  *dst++ = static_cast<std::uint8_t>(value >> 8);
  *dst = static_cast<std::uint8_t>(value >> 16);
}

// Encodes an n-bit integer into the i-th array position.
inline void EncodeUintN(std::uint8_t* dst, const std::size_t i,
                        const std::uint_fast32_t value,
                        const std::uint_fast8_t n) {
  std::size_t bit_i = n * i;
  for (std::uint_fast8_t i = 0; i < n; ++i, ++bit_i)
    dst[bit_i >> 3] |= ((value >> (i % 32)) & 1) << (bit_i & 7);
}

// Encodes a non-empty uint32 array with an encoding that doesn't need to store
// the array size.
//
// The last bit of each item is used as an end-of-array sentinel,
// so the maximum element value that can be encoded is
// `std::numeric_limits<std::uint32_t>::max() >> 1`.
//
// Returns a non-OK status if any of the elements cannot be encoded.
absl::Status EncodeUint32ArrayWithSentinelBit(
    std::string* dst, absl::Span<const std::uint32_t> value);

// Encodes a non-empty uint32 array (from array size and a generator function)
// with an encoding that doesn't need to store the array size.
//
// The last bit of each item is used as an end-of-array sentinel,
// so the maximum element value that can be encoded is
// `std::numeric_limits<std::uint32_t>::max() >> 1`.
//
// Returns a non-OK status if any of the elements cannot be encoded.
absl::Status EncodeUint32ArrayWithSentinelBit(
    std::string* dst, std::size_t size,
    absl::FunctionRef<absl::StatusOr<std::uint32_t>(std::size_t)> gen);

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_INT_ENCODING_INT_ENCODE_H_
