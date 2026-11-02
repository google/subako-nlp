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

#include "subako_nlp/unicode/utf8_fold_case.h"

#include <cstdint>
#include <string>

#include "absl/base/optimization.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "unicode/bytestream.h"
#include "unicode/casemap.h"
#include "unicode/edits.h"
#include "unicode/stringoptions.h"
#include "unicode/utypes.h"

namespace subako_nlp {

absl::Status Utf8FoldCase(uint32_t options, absl::string_view input,
                          std::string& output, icu::Edits* edits) {
  // Handle case where input and output buffers overlap.
  std::string input_copy;
  if (!input.empty() && !output.empty() && input.data() >= output.data() &&
      input.data() < output.data() + output.size()) {
    input_copy = std::string(input);
    input = input_copy;
  }

  output.clear();
  icu::StringByteSink<std::string> sink(&output,
                                        /*initialAppendCapacity=*/input.size());
  if (edits != nullptr && !(options & U_EDITS_NO_RESET)) {
    edits->reset();
  }

  UErrorCode error_code = U_ZERO_ERROR;
  icu::CaseMap::utf8Fold(options, input, sink, edits, error_code);
  if (ABSL_PREDICT_FALSE(U_FAILURE(error_code))) {
    return absl::InvalidArgumentError(
        absl::StrCat("ICU case folding error: ", u_errorName(error_code)));
  }
  if (edits != nullptr) {
    edits->copyErrorTo(error_code);
    if (ABSL_PREDICT_FALSE(U_FAILURE(error_code))) {
      return absl::InvalidArgumentError(
          absl::StrCat("ICU edits error: ", u_errorName(error_code)));
    }
  }

  return absl::OkStatus();
}

absl::Status Utf8FoldCase(absl::string_view input, std::string& output,
                          icu::Edits* edits) {
  return Utf8FoldCase(U_FOLD_CASE_DEFAULT, input, output, edits);
}

absl::Status Utf8FoldCase(uint32_t options, std::string& text,
                          icu::Edits* edits) {
  return Utf8FoldCase(options, text, text, edits);
}

absl::Status Utf8FoldCase(std::string& text, icu::Edits* edits) {
  return Utf8FoldCase(U_FOLD_CASE_DEFAULT, text, text, edits);
}

}  // namespace subako_nlp
