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

#ifndef SUBAKO_NLP_UNICODE_STRIP_H_
#define SUBAKO_NLP_UNICODE_STRIP_H_

#include "absl/functional/function_ref.h"
#include "absl/strings/string_view.h"

namespace subako_nlp {

// Left-trims from `text` code points matching `predicate`.
[[nodiscard]] absl::string_view StripLeading(
    absl::string_view text, absl::FunctionRef<bool(char32_t)> predicate);

// Right-trims from `text` code points matching `predicate`.
[[nodiscard]] absl::string_view StripTrailing(
    absl::string_view text, absl::FunctionRef<bool(char32_t)> predicate);

// Trims from `text` code points matching `predicate`.
[[nodiscard]] absl::string_view StripLeadingAndTrailing(
    absl::string_view text, absl::FunctionRef<bool(char32_t)> predicate);

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_UNICODE_STRIP_H_
