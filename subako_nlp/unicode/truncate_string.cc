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

#include "subako_nlp/unicode/truncate_string.h"

#include <cstddef>
#include <string>

#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "gloop/util/gtl/value_or_die.h"
#include "subako_nlp/unicode/utf8_decode.h"

namespace subako_nlp {

constexpr absl::string_view kEllipsis = "…";

std::string TruncateStringWithEllipsis(absl::string_view input,
                                       int max_code_points) {
  if (max_code_points <= 0) {
    return "";
  }

  const int kEllipsisLen = gtl::ValueOrDie(Utf8StrLen(kEllipsis));
  const bool has_space_for_ellipsis = max_code_points >= kEllipsisLen;
  const int target_code_points =
      has_space_for_ellipsis ? max_code_points - kEllipsisLen : max_code_points;

  int total_code_points = 0;
  std::size_t truncate_index = 0;
  absl::string_view remaining = input;
  while (!remaining.empty()) {
    if (total_code_points == target_code_points) {
      truncate_index = input.size() - remaining.size();
    }
    std::size_t mblen;
    DecodeUtf8(remaining, &mblen);
    remaining.remove_prefix(mblen);
    ++total_code_points;
  }

  if (total_code_points <= max_code_points) {
    return std::string(input);
  }

  if (has_space_for_ellipsis) {
    return absl::StrCat(input.substr(0, truncate_index), kEllipsis);
  } else {
    return std::string(input.substr(0, truncate_index));
  }
}

}  // namespace subako_nlp
