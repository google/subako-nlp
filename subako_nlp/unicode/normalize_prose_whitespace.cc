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

#include "subako_nlp/unicode/normalize_prose_whitespace.h"

#include <cstddef>
#include <string>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "subako_nlp/unicode/icu_edits.h"
#include "subako_nlp/unicode/utf8_decode.h"
#include "unicode/edits.h"
#include "unicode/uchar.h"

namespace subako_nlp {
namespace {

absl::string_view GetReplacement(int newline_count) {
  if (newline_count >= 2) return "\n\n";
  if (newline_count == 1) return "\n";
  return " ";
}

}  // namespace

bool CodePointHasWhiteSpaceProperty(char32_t cp) { return u_isUWhiteSpace(cp); }

absl::Status NormalizeProseWhitespace(
    const NormalizeProseWhitespaceOptions& options, std::string& text,
    icu::Edits* edits) {
  icu::Edits step_edits;
  icu::Edits* const step_edits_ptr = (edits != nullptr) ? &step_edits : nullptr;

  std::string result;
  result.reserve(text.size());

  bool has_changes = false;
  auto append_whitespace = [&](absl::string_view orig_ws,
                               absl::string_view replacement) {
    if (!replacement.empty()) {
      absl::StrAppend(&result, replacement);
    }
    if (orig_ws != replacement) {
      has_changes = true;
      if (step_edits_ptr != nullptr) {
        step_edits_ptr->addReplace(orig_ws.size(), replacement.size());
      }
    } else if (step_edits_ptr != nullptr) {
      step_edits_ptr->addUnchanged(orig_ws.size());
    }
  };

  int whitespace_offset = -1;
  int newline_count = 0;
  absl::string_view remaining = text;

  while (!remaining.empty()) {
    const std::size_t offset = text.size() - remaining.size();
    char32_t cp;
    std::size_t cp_len;
    if (!DecodeUtf8(remaining, &cp, &cp_len)) {
      return absl::InvalidArgumentError(
          absl::StrCat("Invalid UTF-8 at byte ", offset));
    }
    const absl::string_view cp_utf8 = remaining.substr(0, cp_len);
    remaining.remove_prefix(cp_len);
    if (options.is_whitespace(cp)) {
      if (whitespace_offset < 0) whitespace_offset = offset;
      if (cp == U'\n') ++newline_count;
    } else {
      if (whitespace_offset >= 0) {
        const bool is_leading = (whitespace_offset == 0 && result.empty());
        const absl::string_view replacement =
            (is_leading && options.remove_leading)
                ? ""
                : GetReplacement(newline_count);
        append_whitespace(absl::string_view(text).substr(
                              whitespace_offset, offset - whitespace_offset),
                          replacement);
        whitespace_offset = -1;
        newline_count = 0;
      }
      absl::StrAppend(&result, cp_utf8);
      if (step_edits_ptr != nullptr) step_edits_ptr->addUnchanged(cp_len);
    }
  }

  if (whitespace_offset >= 0) {
    const bool is_leading = (whitespace_offset == 0 && result.empty());
    const absl::string_view replacement =
        (options.remove_trailing || (is_leading && options.remove_leading))
            ? ""
            : GetReplacement(newline_count);
    append_whitespace(absl::string_view(text).substr(whitespace_offset),
                      replacement);
  }

  if (has_changes) {
    if (edits != nullptr) {
      ABSL_ASSIGN_OR_RETURN(*edits, ComposeEdits(*edits, step_edits));
    }
    text = std::move(result);
  }
  return absl::OkStatus();
}

}  // namespace subako_nlp
