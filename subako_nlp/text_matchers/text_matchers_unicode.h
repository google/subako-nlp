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

// Unicode property / range matchers.
#ifndef SUBAKO_NLP_TEXT_MATCHERS_TEXT_MATCHERS_UNICODE_H_
#define SUBAKO_NLP_TEXT_MATCHERS_TEXT_MATCHERS_UNICODE_H_

#include <cstdint>

#include "absl/strings/ascii.h"
#include "subako_nlp/text_matchers/text_matchers.h"
#include "unicode/uchar.h"
#include "unicode/uscript.h"

namespace subako_nlp::text_matchers {

// Check whether a code point belongs to the given Unicode block.
static const auto IsInBlock = [](UBlockCode block_code) {
  return CodePointIs([block_code](char32_t c) -> bool {
    return ublock_getCode(c) == block_code;
  });
};

// Do the `Script_Extensions` of a code point contain the given `script_code`?
static const auto HasScript = [](UScriptCode script_code) {
  return CodePointIs([script_code](char32_t c) -> bool {
    return uscript_hasScript(c, script_code);
  });
};

// Check a binary Unicode property for a code point.
//
// The given property must be a binary property, i.e. it must be in the
// [UCHAR_BINARY_START, UCHAR_BINARY_LIMIT) range.
static const auto HasBinaryProperty = [](UProperty binary_property) {
  return CodePointIs([binary_property](char32_t c) -> bool {
    return u_hasBinaryProperty(c, binary_property);
  });
};

// Whether a code point is in any of the Unicode general categories specified
// by the given mask.
//
// NOTE: ICU provides several pre-defined masks, such as `U_GC_N_MASK`.
static const auto HasGeneralCategoryMask = [](std::uint32_t mask) {
  return CodePointIs(
      [mask](char32_t c) -> bool { return (U_GET_GC_MASK(c) & mask) != 0; });
};

// Whether a code point is in the [from, to] range.
static const auto InclusiveRange = [](char32_t from, char32_t to) {
  return CodePointIs([from, to](char32_t c) { return c >= from && c <= to; });
};

// Matches any single code point.
static const auto AnyCodePoint = CodePointIs([](char32_t) { return true; });

static const auto IsAsciiDigit = CodePointIs([](char32_t c) {
  return static_cast<std::uint32_t>(c) <= 0x7F &&
         absl::ascii_isdigit(static_cast<unsigned char>(c));
});

static const auto IsAsciiXDigit = CodePointIs([](char32_t c) {
  return static_cast<std::uint32_t>(c) <= 0x7F &&
         absl::ascii_isxdigit(static_cast<unsigned char>(c));
});

}  // namespace subako_nlp::text_matchers

#endif  // SUBAKO_NLP_TEXT_MATCHERS_TEXT_MATCHERS_UNICODE_H_
