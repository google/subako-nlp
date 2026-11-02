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

#ifndef SUBAKO_NLP_UNICODE_UTF8_DECODE_H_
#define SUBAKO_NLP_UNICODE_UTF8_DECODE_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"

namespace subako_nlp {

static constexpr char32_t kMaxCodePoint = 0x10FFFF;
static constexpr char32_t kReplacementCharacter = 0xFFFD;
static constexpr std::array<char, 3> kReplacementCharacterUtf8 = {
    {'\xEF', '\xBF', '\xBD'}};

// Return (x & 0xC0) == 0x80;
// Since trail bytes are always in [0x80, 0xBF], we can optimize:
inline bool IsTrailByte(char x) { return static_cast<signed char>(x) < -0x40; }

// Returns `true` iff the `c` is in the Unicode code points range.
inline bool IsValidCodePoint(char32_t c) {
  return (static_cast<std::uint32_t>(c) < 0xD800) ||
         (c >= 0xE000 && c <= kMaxCodePoint);
}

// Checks that the input is well-formed UTF-8 and all code points are within
// the Unicode range.
bool IsStructurallyValidUtf8(absl::string_view str);

// Decodes a single code point from the input.
// On error returns false.
//
// The input must not be empty.
[[nodiscard]] bool DecodeUtf8(absl::string_view input, char32_t* code_point,
                              std::size_t* utf8_len);

// Decodes a single code point from the input.
// On error returns `kReplacementCharacter` and sets `mblen` to 1.
//
// The input must not be empty.
char32_t DecodeUtf8(absl::string_view input, std::size_t* mblen);

// Decodes the last code point from the input.
// On error returns false.
//
// The input must not be empty.
[[nodiscard]] bool DecodeLastUtf8(absl::string_view input, char32_t* code_point,
                                  std::size_t* utf8_len);

// Decodes a single code point from the input.
// On error returns `kReplacementCharacter` and sets `mblen` to 1.
//
// The input must not be empty.
char32_t DecodeLastUtf8(absl::string_view input, std::size_t* mblen);

// Returns the value of the first code point in the given UTF-8 input and
// removes it from the input.
//
// Returns an error if the input does not begin with a valid UTF-8 code point.
//
// The input must not be empty.
//
// Example, iterating over code points of a possibly invalid UTF-8 string:
//
//   while (!remaining.empty()) {
//     ABSL_ASSIGN_OR_RETURN(char32_t c, ConsumeFirstUtf8CodePoint(&remaining));
//   }
absl::StatusOr<char32_t> ConsumeFirstUtf8CodePoint(absl::string_view* input);

// Decodes the first code point, removes it from the input,
// and sets `cp_utf8` to the removed input slice and `cp` to the decoded code
// point.
//
// Returns an error if the input does not begin with a valid UTF-8 code point.
//
// The input must not be empty.
absl::Status ConsumeFirstUtf8CodePoint(absl::string_view* input,
                                       absl::string_view* cp_utf8,
                                       char32_t* cp);

// Returns the value of the last code point in the given UTF-8 input and
// removes it from the input.
//
// Returns an error if the input does not end with a valid UTF-8 code point.
//
// The input must not be empty.
absl::StatusOr<char32_t> ConsumeLastUtf8CodePoint(absl::string_view* input);

// Decodes the last code point, removes it from the input.
// Returns an error on invalid UTF-8.
//
// The input must not be empty.
absl::Status ConsumeLastUtf8CodePoint(absl::string_view* input,
                                      absl::string_view* cp_utf8, char32_t* cp);

// Returns the position of the last UTF-8 code point.
// Input must be valid non-empty UTF-8.
inline std::size_t UnsafeLastUtf8CodePointStart(absl::string_view input) {
  std::size_t end = input.size();
  while (IsTrailByte(input[--end])) {
  }
  return end;
}

// Input must be non-empty and structurally valid.
inline absl::string_view UnsafeLastUtf8CodePointSlice(absl::string_view input) {
  return input.substr(UnsafeLastUtf8CodePointStart(input));
}

// Returns the value of the last code point in the given UTF-8 input.
// Input must be non-empty and structurally valid.
inline char32_t UnsafeLastUtf8CodePoint(absl::string_view input) {
  std::size_t len;
  return DecodeLastUtf8(input, &len);
}

// Returns the value of the last code point in the given UTF-8 input.
// Input must be non-empty and structurally valid.
inline char32_t UnsafeConsumeLastUtf8CodePoint(absl::string_view* input) {
  std::size_t len;
  const char32_t result = DecodeLastUtf8(*input, &len);
  input->remove_suffix(len);
  return result;
}

// Consumes the last UTF-8 code point from the input.
// The input must be non-empty and valid UTF-8.
inline absl::string_view UnsafeConsumeLastUtf8CodePointSlice(
    absl::string_view* input) {
  const absl::string_view result = UnsafeLastUtf8CodePointSlice(*input);
  input->remove_suffix(result.size());
  return result;
}

// Returns the value of the first code point in the given UTF-8 input
// and removes it from the input.
//
// The input must be non-empty and valid UTF-8.
//
// Example, iterating over code points of a valid UTF-8 string:
//
//   while (!remaining.empty()) {
//     char32_t c = UnsafeConsumeFirstUtf8CodePoint(&remaining);
//   }
char32_t UnsafeConsumeFirstUtf8CodePoint(absl::string_view* input);

// Returns the number of code units in the first code point of UTF-8-encoded
// `src`. `src` must not be empty / nullptr.
//
// Returns 1 if `src` does not start with a valid UTF-8 leading byte.
inline std::size_t FirstUtf8CodePointLen(const char* src) {
  // A lookup table of 2-bit values in [0, 3] range, representing code point
  // length - 1. Generated with the following code:
  // $ ruby -e 'p "0000000000000000000000001111223".reverse.to_i(4).to_s(16)'
  constexpr uint64_t kLookup = 0x3a55000000000000ull;
  return ((kLookup >> (2 * (static_cast<unsigned char>(*src) >> 3))) & 0x3) + 1;
}
inline std::size_t FirstUtf8CodePointLen(absl::string_view src) {
  return FirstUtf8CodePointLen(src.data());
}

// Returns the substring of the first code point in the given UTF-8 input.
// The input must be non-empty and valid UTF-8.
inline absl::string_view UnsafeFirstUtf8CodePointSlice(
    absl::string_view input) {
  return input.substr(0, FirstUtf8CodePointLen(input.data()));
}

// Returns the value of the first code point in the given UTF-8 input.
// Input must be non-empty and structurally valid.
inline char32_t UnsafeFirstUtf8CodePoint(absl::string_view input) {
  std::size_t len;
  return DecodeUtf8(UnsafeFirstUtf8CodePointSlice(input), &len);
}

// Consumes the first UTF-8 code point from the input.
// The input must be non-empty and valid UTF-8.
inline absl::string_view UnsafeConsumeFirstUtf8CodePointSlice(
    absl::string_view* input) {
  const std::size_t len = FirstUtf8CodePointLen(input->data());
  const absl::string_view result = input->substr(0, len);
  input->remove_prefix(len);
  return result;
}

// Returns number of Unicode code points in UTF-8 string or an error on invalid
// UTF-8 string.
absl::StatusOr<std::size_t> Utf8StrLen(absl::string_view input);

// Converts an input UTF-8 string into a vector of string views representing
// individual Unicode code points. Returns an error on invalid UTF-8.
absl::StatusOr<std::vector<absl::string_view>> Utf8CodePointSlices(
    absl::string_view input);

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_UNICODE_UTF8_DECODE_H_
