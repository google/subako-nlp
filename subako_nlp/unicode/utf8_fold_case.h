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

#ifndef SUBAKO_NLP_UNICODE_UTF8_FOLD_CASE_H_
#define SUBAKO_NLP_UNICODE_UTF8_FOLD_CASE_H_

#include <cstdint>
#include <string>

#include "absl/status/status.h"
#include "absl/strings/string_view.h"
#include "unicode/edits.h"

namespace subako_nlp {

// Case-folds a UTF-8 string and writes the result to `output`.
// Optionally records edits in `edits`.
//
// Case folding is locale-independent and not context-sensitive.
//
// If `input` and `output` refer to or overlap the same buffer, `input` is
// safely copied before `output` is modified.
absl::Status Utf8FoldCase(absl::string_view input, std::string& output,
                          icu::Edits* edits = nullptr);

// Case-folds a UTF-8 string using the specified ICU fold options (e.g.
// U_FOLD_CASE_DEFAULT or U_FOLD_CASE_EXCLUDE_SPECIAL_I) and writes the result
// to `output`.
// Optionally records edits in `edits`.
absl::Status Utf8FoldCase(uint32_t options, absl::string_view input,
                          std::string& output, icu::Edits* edits = nullptr);

// Case-folds a UTF-8 string in-place.
// Optionally records edits in `edits`.
absl::Status Utf8FoldCase(std::string& text, icu::Edits* edits = nullptr);

// Case-folds a UTF-8 string in-place using the specified ICU fold options.
// Optionally records edits in `edits`.
absl::Status Utf8FoldCase(uint32_t options, std::string& text,
                          icu::Edits* edits = nullptr);

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_UNICODE_UTF8_FOLD_CASE_H_
