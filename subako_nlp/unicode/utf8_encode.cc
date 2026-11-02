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

#include "subako_nlp/unicode/utf8_encode.h"

#include <cstddef>
#include <string>

#include "absl/types/span.h"
#include "subako_nlp/unicode/utf8_decode.h"

namespace subako_nlp {

int UnsafeEncodeUtf8(char32_t c, char* output) {
  if (c <= 0x7F) {
    *output = static_cast<char>(c);
    return 1;
  }
  if (c <= 0x7FF) {
    output[1] = 0x80 | (c & 0x3F);
    c >>= 6;
    output[0] = 0xC0 | c;
    return 2;
  }
  if (c <= 0xFFFF) {
    output[2] = 0x80 | (c & 0x3F);
    c >>= 6;
    output[1] = 0x80 | (c & 0x3F);
    c >>= 6;
    output[0] = 0xE0 | c;
    return 3;
  }

  // Sanity check.
  if (c > kMaxCodePoint) c = kReplacementCharacter;

  output[3] = 0x80 | (c & 0x3F);
  c >>= 6;
  output[2] = 0x80 | (c & 0x3F);
  c >>= 6;
  output[1] = 0x80 | (c & 0x3F);
  c >>= 6;
  output[0] = 0xF0 | c;
  return 4;
}

std::string UnsafeEncodeUtf8(absl::Span<const char32_t> code_points) {
  std::string out;
  out.reserve(code_points.size());
  for (const char32_t cp : code_points) {
    char buf[4];
    const int len = UnsafeEncodeUtf8(cp, buf);
    out.append(buf, len);
  }
  return out;
}

std::string UnsafeEncodeUtf8(char32_t c) {
  char out[4];
  return std::string(out, UnsafeEncodeUtf8(c, out));
}

bool EncodeUtf8(char32_t c, char* output, std::size_t* len) {
  if (!IsValidCodePoint(c)) {
    *len = kReplacementCharacterUtf8.size();
    for (char c : kReplacementCharacterUtf8) *output++ = c;
    return false;
  }
  *len = UnsafeEncodeUtf8(c, output);
  return true;
}

bool AppendUtf8(char32_t c, std::size_t* len, std::string* out) {
  char buf[4];
  if (!EncodeUtf8(c, buf, len)) return false;
  out->append(&buf[0], *len);
  return true;
}

}  // namespace subako_nlp
