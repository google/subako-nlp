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

#include "subako_nlp/int_encoding/int_encode.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "gloop/util/status/ret_check.h"

namespace subako_nlp {
namespace {

char* EncodeVarint32(char* dst, std::uint32_t v) {
  unsigned char* ptr = reinterpret_cast<unsigned char*>(dst);
  static const int B = 128;
  if (v < (1 << 7)) {
    *(ptr++) = v;
  } else if (v < (1 << 14)) {
    *(ptr++) = v | B;
    *(ptr++) = v >> 7;
  } else if (v < (1 << 21)) {
    *(ptr++) = v | B;
    *(ptr++) = (v >> 7) | B;
    *(ptr++) = v >> 14;
  } else if (v < (1 << 28)) {
    *(ptr++) = v | B;
    *(ptr++) = (v >> 7) | B;
    *(ptr++) = (v >> 14) | B;
    *(ptr++) = v >> 21;
  } else {
    *(ptr++) = v | B;
    *(ptr++) = (v >> 7) | B;
    *(ptr++) = (v >> 14) | B;
    *(ptr++) = (v >> 21) | B;
    *(ptr++) = v >> 28;
  }
  return reinterpret_cast<char*>(ptr);
}

char* EncodeVarint64(char* dst, std::uint64_t v) {
  static const int B = 128;
  unsigned char* ptr = reinterpret_cast<unsigned char*>(dst);
  while (v >= B) {
    *(ptr++) = (v & (B - 1)) | B;
    v >>= 7;
  }
  *(ptr++) = static_cast<unsigned char>(v);
  return reinterpret_cast<char*>(ptr);
}

}  // namespace

void EncodeVarint32(std::string* dst, std::uint32_t v) {
  char buf[5];
  char* ptr = EncodeVarint32(buf, v);
  dst->append(buf, ptr - buf);
}

void EncodeVarint64(std::string* dst, std::uint64_t v) {
  char buf[10];
  char* ptr = EncodeVarint64(buf, v);
  dst->append(buf, ptr - buf);
}

absl::Status EncodeUint32ArrayWithSentinelBit(
    std::string* dst, absl::Span<const std::uint32_t> value) {
  return EncodeUint32ArrayWithSentinelBit(
      dst, value.size(),
      [value](std::size_t i) -> absl::StatusOr<std::uint32_t> {
        return value[i];
      });
}

absl::Status EncodeUint32ArrayWithSentinelBit(
    std::string* dst, std::size_t size,
    absl::FunctionRef<absl::StatusOr<std::uint32_t>(std::size_t)> gen) {
  RET_CHECK_GE(size, 1);
  std::size_t i = 0;
  for (; i < size - 1; ++i) {
    ABSL_ASSIGN_OR_RETURN(const std::uint32_t x, gen(i));
    RET_CHECK_LE(x, std::numeric_limits<std::uint32_t>::max() >> 1);
    EncodeVarint32(dst, x << 1);
  }
  ABSL_ASSIGN_OR_RETURN(const std::uint32_t x, gen(i));
  RET_CHECK_LE(x, std::numeric_limits<std::uint32_t>::max() >> 1);
  EncodeVarint32(dst, (x << 1) | 1);
  return absl::OkStatus();
}

}  // namespace subako_nlp
