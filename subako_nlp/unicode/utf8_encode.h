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

#ifndef SUBAKO_NLP_UNICODE_UTF8_ENCODE_H_
#define SUBAKO_NLP_UNICODE_UTF8_ENCODE_H_

#include <cstddef>
#include <string>

#include "absl/base/attributes.h"
#include "absl/types/span.h"

namespace subako_nlp {

// Encodes a single code point.
// Output must be at least 4 chars long.
// Returns the number of code units in the encoded code point.
//
// `c` must be a valid code point.
int UnsafeEncodeUtf8(char32_t c, char* output);

// Encodes a single code point.
//
// `c` must be a valid code point.
std::string UnsafeEncodeUtf8(char32_t c);

std::string UnsafeEncodeUtf8(absl::Span<const char32_t> code_points);

// Encodes a single code point.
// Output must be at least 4 chars long.
// `len` is set to the number of code units written.
//
// If `c` is not a valid code point, writes REPLACEMENT CHARACTER (U+FFFD) to
// the output and returns `false`.
[[nodiscard]] bool EncodeUtf8(char32_t c, char* output, std::size_t* len);

// Appends the given code point as UTF-8 if it is a valid code point.
// If invalid, does not append anything and returns `false`.
[[nodiscard]] bool AppendUtf8(char32_t c, std::size_t* len, std::string* out);

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_UNICODE_UTF8_ENCODE_H_
