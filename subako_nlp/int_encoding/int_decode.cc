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

#include "subako_nlp/int_encoding/int_decode.h"

#include <cstddef>
#include <cstdint>
#include <utility>

#include "absl/base/nullability.h"
#include "absl/strings/string_view.h"

namespace subako_nlp {

namespace {

const char* absl_nullable DecodeVarint64Ptr(const char* p, const char* limit,
                                            std::uint64_t* value) {
  std::uint64_t result = 0;
  for (std::uint32_t shift = 0; shift <= 63 && p < limit; shift += 7) {
    std::uint64_t byte = *(reinterpret_cast<const unsigned char*>(p));
    p++;
    if (byte & 128) {
      // More bytes are present
      result |= ((byte & 127) << shift);
    } else {
      result |= (byte << shift);
      *value = result;
      return reinterpret_cast<const char*>(p);
    }
  }
  return nullptr;
}

const char* absl_nullable DecodeVarint32PtrFallback(const char* p,
                                                    const char* limit,
                                                    std::uint32_t* value) {
  std::uint32_t result = 0;
  for (std::uint32_t shift = 0; shift <= 28 && p < limit; shift += 7) {
    std::uint32_t byte = *(reinterpret_cast<const unsigned char*>(p));
    p++;
    if (byte & 128) {
      // More bytes are present
      result |= ((byte & 127) << shift);
    } else {
      result |= (byte << shift);
      *value = result;
      return reinterpret_cast<const char*>(p);
    }
  }
  return nullptr;
}

const char* absl_nullable DecodeVarint32Ptr(const char* p, const char* limit,
                                            std::uint32_t* value) {
  if (p < limit) {
    std::uint32_t result = *(reinterpret_cast<const unsigned char*>(p));
    if ((result & 128) == 0) {
      *value = result;
      return p + 1;
    }
  }
  return DecodeVarint32PtrFallback(p, limit, value);
}
}  // namespace

bool DecodeVarint32(absl::string_view* input, std::uint32_t* value) {
  const char* p = input->data();
  const char* limit = p + input->size();
  const char* q = DecodeVarint32Ptr(p, limit, value);
  if (q == nullptr) {
    return false;
  } else {
    *input = absl::string_view(q, limit - q);
    return true;
  }
}

bool DecodeVarint64(absl::string_view* input, std::uint64_t* value) {
  const char* p = input->data();
  const char* limit = p + input->size();
  const char* q = DecodeVarint64Ptr(p, limit, value);
  if (q == nullptr) {
    return false;
  } else {
    *input = absl::string_view(q, limit - q);
    return true;
  }
}

std::pair<std::size_t, std::size_t> FindUint32ArrayWithSentinelBitSizeAndEnd(
    absl::string_view data) {
  bool prev_trail = true;
  std::size_t i = 0;
  std::size_t count = 1;
  while (true) {
    auto byte = static_cast<std::uint8_t>(data[i]);
    if (prev_trail) {
      // We're at the start of the next varint.
      if ((byte & 1) == 1) {
        // It has the sentinel bit, meaning this is the last varint.
        // Seek to its end.
        while (!IsVarintTrailByte(byte)) {
          byte = static_cast<std::uint8_t>(data[++i]);
        }
        break;
      }
    }
    prev_trail = IsVarintTrailByte(byte);
    count += static_cast<std::size_t>(prev_trail);
    ++i;
  }
  return {count, i + 1};
}

}  // namespace subako_nlp
