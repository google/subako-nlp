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

#include "subako_nlp/unicode/unicode_string.h"

#include <cstddef>
#include <cstdint>
#include <ostream>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "gloop/util/gtl/unique_array.h"
#include "subako_nlp/unicode/utf8_decode.h"

namespace subako_nlp {

absl::StatusOr<UnicodeString> UnicodeString::FromUTF8(
    absl::string_view utf8_str) {
  UnicodeString result;
  ABSL_RETURN_IF_ERROR(result.Set(utf8_str));
  return result;
}

absl::Status UnicodeString::Set(absl::string_view str) {
  ABSL_ASSIGN_OR_RETURN(num_code_points_, Utf8StrLen(str));
  str_ = str;
  data_ = gtl::MakeUniqueArrayForOverwrite<uint32_t>(data_size());

  char32_t* code_points = reinterpret_cast<char32_t*>(data_.data());
  uint32_t* utf8_to_code_points = &data_[num_code_points_];
  uint32_t* code_points_to_utf8 = &data_[num_code_points_ + str.size() + 1];

  std::size_t code_point_index = 0;
  std::size_t utf8_index = 0;
  while (!str.empty()) {
    // No need to check for errors because well-formedness is validated in the
    // `Utf8StrLen` call above.
    std::size_t cp_len;
    const char32_t code_point = DecodeUtf8(str, &cp_len);
    str.remove_prefix(cp_len);

    *code_points++ = code_point;

    *code_points_to_utf8++ = utf8_index;
    for (int i = 0; i < cp_len; i++) {
      *utf8_to_code_points++ = code_point_index;
    }
    ++code_point_index;
    utf8_index += cp_len;
  }
  *code_points_to_utf8++ = utf8_index;
  *utf8_to_code_points++ = code_point_index;

  return absl::OkStatus();
}

void UnicodeString::clear() {
  str_ = {};
  num_code_points_ = 0;
  data_ = nullptr;
}

std::ostream& operator<<(std::ostream& os, const UnicodeString& us) {
  return os << us.str();
}

}  // namespace subako_nlp
