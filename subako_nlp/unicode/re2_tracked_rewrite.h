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

#ifndef SUBAKO_NLP_UNICODE_RE2_TRACKED_REWRITE_H_
#define SUBAKO_NLP_UNICODE_RE2_TRACKED_REWRITE_H_

#include <memory>
#include <string>

#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "re2/re2.h"
#include "unicode/edits.h"

namespace subako_nlp {

// The maximum number of capturing groups allowed in a rewrite rule's regexp.
inline constexpr int kMaxRewriteInContextCapturingGroups = 15;

// Compiles a regular expression pattern with surrounding non-capturing context:
//   "(?:<left_context>)(<match>)(?:<right_context>)"
//
// Validates that neither `left_context` nor `right_context` contains capturing
// groups.
// Capturing group 1 is guaranteed to be `match`. Any capturing groups inside
// `match` become groups 2, 3, etc.
absl::StatusOr<std::unique_ptr<RE2>> CompileContextRegexp(
    absl::string_view left_context, absl::string_view match,
    absl::string_view right_context);

// Rewrites `text` in-place by searching for occurrences of `regexp` and
// replacing the matched portion with the string produced by `replacer`.
//
// Precondition: `regexp` must be compiled via `CompileContextRegexp`.
//
// For each match:
// - The target match is passed to `replacer` to be replaced.
// - Any left context before the match is preserved in the output.
// - Any right context after the match is preserved and not consumed, allowing
//   overlapping context matches.
// - `matches` span is passed to `replacer`, where `matches[0]` is the target
//   match and subsequent elements matches[1], matches[2] correspond to
//   capturing groups inside the target match.
// - `edits` is a pointer to an `icu::Edits` object for edit tracking of this
//   replacement (or nullptr if overall edit tracking is disabled). When
//   non-null, `replacer` must record the edits corresponding to replacing
//   `matches[0]` into `*edits` (e.g. via `AppendWithBackrefs` or
//   `edits->addReplace(...)` / `edits->addUnchanged(...)`).
// - If `replacer(matches, out, edits)` returns true:
//   - The text appended to `out` by `replacer` replaces the target match.
// - If `replacer(matches, out, edits)` returns false:
//   - It is assumed that no replacement has been made, and search continues
//     as if the target pattern did not match at that position.
// - If `replacer(matches, out, edits)` returns a non-OK status:
//   - The rewrite stops immediately and `RewriteInContext` returns that status.
//
// Edit tracking (`edits`):
// - If `edits` is nullptr, no edit tracking is performed.
// - If `edits` is non-null:
//   - `*edits` MUST be pre-initialized (e.g.
//   `edits->addUnchanged(text.size())`).
//     Passing an uninitialized `edits` object will result in an error when
//     edits are composed.
//   - When replacements occur, this rewrite step's edits are composed onto
//     `*edits` via `ComposeEdits`.
//   - This allows chaining multiple `RewriteInContext` calls on the same `text`
//     and `edits` so that `*edits` continually tracks the cumulative
//     transformation from the original input to the current state of `text`.
absl::Status RewriteInContext(const RE2& regexp,
                              absl::FunctionRef<absl::StatusOr<bool>(
                                  absl::Span<const absl::string_view> matches,
                                  std::string& out, icu::Edits* edits)>
                                  replacer,
                              std::string& text, icu::Edits* edits = nullptr);

// Appends `rewrite` to `out`, replacing backslash substitutions with elements
// from `matches`:
// - \\ is replaced by a literal backslash.
// - \0 through \9 are replaced by the corresponding element in `matches`.
//
// Precondition: `matches` must be an array of captures from RE2::Match.
//
// If an escape sequence is invalid or references a group index >=
// matches.size(), returns an InvalidArgumentError and leaves `out` unchanged.
//
// If `edits` is non-null and `rewrite` is a backreference to a capturing group
// that is a subspan of `matches[0]` (such as "\\1" or "\\0"), fine-grained
// edits are recorded in `*edits` reflecting prefix/suffix deletions around the
// group.
absl::Status AppendWithBackrefs(absl::string_view rewrite,
                                absl::Span<const absl::string_view> matches,
                                std::string& out, icu::Edits* edits = nullptr);

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_UNICODE_RE2_TRACKED_REWRITE_H_
