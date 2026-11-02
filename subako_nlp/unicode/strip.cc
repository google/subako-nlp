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

#include "subako_nlp/unicode/strip.h"

#include <algorithm>
#include <cstddef>

#include "absl/algorithm/container.h"
#include "absl/functional/function_ref.h"
#include "absl/strings/string_view.h"
#include "subako_nlp/unicode/utf8_code_point_iterator.h"

namespace subako_nlp {

absl::string_view StripLeading(absl::string_view text,
                               absl::FunctionRef<bool(char32_t)> predicate) {
  const UnsafeUtf8CodePoints code_points{text};
  auto it = absl::c_find_if_not(code_points, predicate);
  return text.substr(static_cast<size_t>(it.ptr() - text.data()));
}

absl::string_view StripTrailing(absl::string_view text,
                                absl::FunctionRef<bool(char32_t)> predicate) {
  const UnsafeUtf8CodePoints code_points{text};
  auto it =
      std::find_if_not(code_points.rbegin(), code_points.rend(), predicate);
  return text.substr(0, static_cast<size_t>(it.base().ptr() - text.data()));
}

absl::string_view StripLeadingAndTrailing(
    absl::string_view text, absl::FunctionRef<bool(char32_t)> predicate) {
  return StripTrailing(StripLeading(text, predicate), predicate);
}

}  // namespace subako_nlp
