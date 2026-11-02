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

#include "subako_nlp/unicode/utf8_decode.h"

#include <cstddef>
#include <vector>

#include "absl/base/optimization.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"

namespace subako_nlp {

namespace {

bool Is2ByteLead(char c) {
  return (static_cast<unsigned char>(c) & 0xE0) == 0xC0;
}
bool Is3ByteLead(char c) {
  return (static_cast<unsigned char>(c) & 0xF0) == 0xE0;
}
bool Is4ByteLead(char c) {
  return (static_cast<unsigned char>(c) & 0xF8) == 0xF0;
}

char32_t Decode2Byte(char c1, char c2) {
  return ((static_cast<unsigned char>(c1) & 0x1F) << 6u) |
         ((static_cast<unsigned char>(c2) & 0x3F));
}
char32_t Decode3Byte(char c1, char c2, char c3) {
  return ((static_cast<unsigned char>(c1) & 0x0F) << 12u) |
         ((static_cast<unsigned char>(c2) & 0x3F) << 6u) |
         ((static_cast<unsigned char>(c3) & 0x3F));
}
char32_t Decode4Byte(char c1, char c2, char c3, char c4) {
  return ((static_cast<unsigned char>(c1) & 0x07) << 18u) |
         ((static_cast<unsigned char>(c2) & 0x3F) << 12u) |
         ((static_cast<unsigned char>(c3) & 0x3F) << 6u) |
         ((static_cast<unsigned char>(c4) & 0x3F));
}

bool IsValid2Byte(char32_t cp) { return cp >= 0x0080 && IsValidCodePoint(cp); }
bool IsValid3Byte(char32_t cp) { return cp >= 0x0800 && IsValidCodePoint(cp); }
bool IsValid4Byte(char32_t cp) { return cp >= 0x10000 && IsValidCodePoint(cp); }

}  // namespace

bool IsStructurallyValidUtf8(absl::string_view str) {
  char32_t cp;
  std::size_t cp_len;
  while (!str.empty()) {
    if (!DecodeUtf8(str, &cp, &cp_len)) return false;
    str.remove_prefix(cp_len);
  }
  return true;
}

bool DecodeUtf8(absl::string_view input, char32_t* code_point,
                std::size_t* utf8_len) {
  DCHECK(!input.empty());
  const std::size_t len = input.size();
  const unsigned char* begin =
      reinterpret_cast<const unsigned char*>(input.data());

  if (static_cast<unsigned char>(begin[0]) < 0x80) {
    *utf8_len = 1;
    *code_point = static_cast<unsigned char>(begin[0]);
    return true;
  }
  if (len >= 2 && Is2ByteLead(begin[0])) {
    const char32_t cp = Decode2Byte(begin[0], begin[1]);
    if (ABSL_PREDICT_TRUE(IsTrailByte(begin[1]) && IsValid2Byte(cp))) {
      *utf8_len = 2;
      *code_point = cp;
      return true;
    }
  } else if (len >= 3 && Is3ByteLead(begin[0])) {
    const char32_t cp = Decode3Byte(begin[0], begin[1], begin[2]);
    if (ABSL_PREDICT_TRUE(IsTrailByte(begin[1]) && IsTrailByte(begin[2]) &&
                          IsValid3Byte(cp))) {
      *utf8_len = 3;
      *code_point = cp;
      return true;
    }
  } else if (len >= 4 && Is4ByteLead(begin[0])) {
    const char32_t cp = Decode4Byte(begin[0], begin[1], begin[2], begin[3]);
    if (ABSL_PREDICT_TRUE(IsTrailByte(begin[1]) && IsTrailByte(begin[2]) &&
                          IsTrailByte(begin[3]) && IsValid4Byte(cp))) {
      *utf8_len = 4;
      *code_point = cp;
      return true;
    }
  }
  return false;
}

char32_t DecodeUtf8(absl::string_view input, std::size_t* mblen) {
  char32_t cp;
  if (!DecodeUtf8(input, &cp, mblen)) {
    *mblen = 1;
    return kReplacementCharacter;
  }
  return cp;
}

bool DecodeLastUtf8(absl::string_view input, char32_t* code_point,
                    std::size_t* utf8_len) {
  DCHECK(!input.empty());
  const size_t last = input.size() - 1;
  const char c0 = input[last];
  if (static_cast<unsigned char>(c0) < 0x80) {
    *utf8_len = 1;
    *code_point = static_cast<unsigned char>(c0);
    return true;
  }
  if (ABSL_PREDICT_FALSE(last == 0)) return false;
  const char c1 = input[last - 1];
  if (IsTrailByte(c1)) {
    if (ABSL_PREDICT_FALSE(last == 1)) return false;
    const char c2 = input[last - 2];
    if (IsTrailByte(c2)) {
      if (ABSL_PREDICT_FALSE(last == 2)) return false;
      const char c3 = input[last - 3];
      if (ABSL_PREDICT_FALSE(IsTrailByte(c3))) return false;
      const char32_t cp = Decode4Byte(c3, c2, c1, c0);
      if (ABSL_PREDICT_FALSE(!IsValid4Byte(cp))) return false;
      *utf8_len = 4;
      *code_point = cp;
      return true;
    } else {
      if (ABSL_PREDICT_FALSE(!Is3ByteLead(c2))) return false;
      const char32_t cp = Decode3Byte(c2, c1, c0);
      if (ABSL_PREDICT_FALSE(!IsValid3Byte(cp))) return false;
      *utf8_len = 3;
      *code_point = cp;
      return true;
    }
  } else {
    if (ABSL_PREDICT_FALSE(!Is2ByteLead(c1))) return false;
    const char32_t cp = Decode2Byte(c1, c0);
    if (ABSL_PREDICT_FALSE(!IsValid2Byte(cp))) return false;
    *utf8_len = 2;
    *code_point = cp;
    return true;
  }
  return false;
}

char32_t DecodeLastUtf8(absl::string_view input, std::size_t* mblen) {
  char32_t cp;
  if (!DecodeLastUtf8(input, &cp, mblen)) {
    *mblen = 1;
    return kReplacementCharacter;
  }
  return cp;
}

absl::Status ConsumeFirstUtf8CodePoint(absl::string_view* input,
                                       absl::string_view* cp_utf8,
                                       char32_t* cp) {
  std::size_t len;
  if (!DecodeUtf8(*input, cp, &len)) {
    return absl::InvalidArgumentError("Invalid UTF-8");
  }
  *cp_utf8 = input->substr(0, len);
  input->remove_prefix(len);
  return absl::OkStatus();
}

absl::StatusOr<char32_t> ConsumeFirstUtf8CodePoint(absl::string_view* input) {
  std::size_t len;
  char32_t result;
  if (!DecodeUtf8(*input, &result, &len)) {
    return absl::InvalidArgumentError("Invalid UTF-8");
  }
  input->remove_prefix(len);
  return result;
}

absl::Status ConsumeLastUtf8CodePoint(absl::string_view* input,
                                      absl::string_view* cp_utf8,
                                      char32_t* cp) {
  std::size_t len;
  if (!DecodeLastUtf8(*input, cp, &len)) {
    return absl::InvalidArgumentError("Invalid UTF-8");
  }
  *cp_utf8 = input->substr(input->size() - len);
  input->remove_suffix(len);
  return absl::OkStatus();
}

absl::StatusOr<char32_t> ConsumeLastUtf8CodePoint(absl::string_view* input) {
  std::size_t len;
  char32_t result;
  if (!DecodeLastUtf8(*input, &result, &len)) {
    return absl::InvalidArgumentError("Invalid UTF-8");
  }
  input->remove_suffix(len);
  return result;
}

char32_t UnsafeConsumeFirstUtf8CodePoint(absl::string_view* input) {
  std::size_t len;
  char32_t result = DecodeUtf8(*input, &len);
  input->remove_prefix(len);
  return result;
}

absl::StatusOr<std::size_t> Utf8StrLen(absl::string_view input) {
  std::size_t length = 0;
  absl::string_view remaining = input;
  while (!remaining.empty()) {
    char32_t cp;
    std::size_t cp_len;
    if (!DecodeUtf8(remaining, &cp, &cp_len)) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Invalid UTF-8 at byte ", input.size() - remaining.size()));
    }
    remaining.remove_prefix(cp_len);
    ++length;
  }
  return length;
}

absl::StatusOr<std::vector<absl::string_view>> Utf8CodePointSlices(
    absl::string_view input) {
  std::vector<absl::string_view> characters;
  auto remaining = input;
  while (!remaining.empty()) {
    absl::string_view character;
    char32_t code_point;
    ABSL_RETURN_IF_ERROR(
        ConsumeFirstUtf8CodePoint(&remaining, &character, &code_point))
        << " at byte " << input.size() - remaining.size();
    characters.push_back(character);
  }
  return characters;
}

}  // namespace subako_nlp
