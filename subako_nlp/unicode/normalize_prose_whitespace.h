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

#ifndef SUBAKO_NLP_UNICODE_NORMALIZE_PROSE_WHITESPACE_H_
#define SUBAKO_NLP_UNICODE_NORMALIZE_PROSE_WHITESPACE_H_

#include <string>

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "unicode/edits.h"

namespace subako_nlp {

// Returns true if the given code point has the Unicode White_Space property.
//
// This is identical to `u_isUWhiteSpace` but has a function signature that
// allows it to be used as a callback for `NormalizeProseWhitespaceOptions`.
bool CodePointHasWhiteSpaceProperty(char32_t cp);

// Options for `NormalizeProseWhitespace`.
struct NormalizeProseWhitespaceOptions {
  // If true, removes leading whitespace instead of collapsing it.
  bool remove_leading = false;

  // If true, removes trailing whitespace instead of collapsing it.
  bool remove_trailing = false;

  // Returns true if the given code point is considered whitespace.
  bool (*absl_nonnull is_whitespace)(char32_t) = CodePointHasWhiteSpaceProperty;
};

// Normalizes and collapses all consecutive whitespace in a UTF-8 string to one
// of the following separators:
//   - a single space (" ")
//   - a single newline ("\n")
//   - a double newline ("\n\n")
//
// Whitespace is any code point with the Unicode property `White_Space`.
// A sequence containing two or more newlines collapses to a double newline
// ("\n\n"), a sequence containing a single newline collapses to a single
// newline ("\n"), and any other whitespace sequence collapses to a single space
// (" ").
//
// This intends to preserve semantic newlines while normalizing other
// whitespace. For example, in a poem, individual lines may be separated
// by a newline, which carries semantic meaning. Two or more consecutive
// newlines generally indicate a paragraph break, and they are collapsed to just
// 2 newlines by this function. Everything else is collapsed to a single space.
//
// Edit tracking (`edits`):
// - If `edits` is nullptr, no edit tracking is performed.
// - If `edits` is non-null:
//   - `*edits` MUST be pre-initialized (e.g.
//   `edits->addUnchanged(text.size())`).
//     Passing an uninitialized `edits` object will result in an error when
//     edits are composed.
//   - When changes occur, this step's whitespace edits are composed onto
//     `*edits` via `ComposeEdits`.
//   - This allows chaining multiple normalization or rewrite calls on the same
//     `text` and `edits` so that `*edits` continually tracks the cumulative
//     transformation from the original input to the current state of `text`.
//
// Returns an error if `text` is not valid UTF-8, or if composing `edits` fails.
absl::Status NormalizeProseWhitespace(
    const NormalizeProseWhitespaceOptions& options, std::string& text,
    icu::Edits* edits = nullptr);

inline absl::Status NormalizeProseWhitespace(std::string& text,
                                             icu::Edits* edits = nullptr) {
  return NormalizeProseWhitespace(/*options=*/{}, text, edits);
}

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_UNICODE_NORMALIZE_PROSE_WHITESPACE_H_
