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

#include "subako_nlp/unicode/utf8_normalize.h"

#include <string>

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/status_builder.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/source_location.h"
#include "unicode/bytestream.h"
#include "unicode/edits.h"
#include "unicode/normalizer2.h"
#include "unicode/utypes.h"

namespace subako_nlp {

namespace {

const icu::Normalizer2& GetNFCNormalizer() {
  // Succeeds because the data is statically built into ICU4C.
  UErrorCode error_code = UErrorCode::U_ZERO_ERROR;
  static const icu::Normalizer2* instance =
      icu::Normalizer2::getNFCInstance(error_code);
  return *instance;
}

const icu::Normalizer2& GetNFDNormalizer() {
  // Succeeds because the data is statically built into ICU4C.
  UErrorCode error_code = UErrorCode::U_ZERO_ERROR;
  static const icu::Normalizer2* instance =
      icu::Normalizer2::getNFDInstance(error_code);
  return *instance;
}

const icu::Normalizer2& GetNFKCNormalizer() {
  // Succeeds because the dependency bakes the data into the executable.
  UErrorCode error_code = UErrorCode::U_ZERO_ERROR;
  static const icu::Normalizer2* instance =
      icu::Normalizer2::getNFKCInstance(error_code);
  return *instance;
}

absl::Status ProcessErrorCode(const absl::SourceLocation& source_loc,
                              UErrorCode error_code) {
  if (error_code != UErrorCode::U_ZERO_ERROR) {
    return absl::StatusBuilder(absl::StatusCode::kInvalidArgument, source_loc)
           << "Unicode error: " << u_errorName(error_code);
  }
  return absl::OkStatus();
}

absl::Status Normalize(const icu::Normalizer2& normalizer,
                       absl::string_view input, std::string* output,
                       icu::Edits* absl_nullable edits) {
  std::string input_copy;
  if (input.data() == output->data()) {
    input_copy = std::string(input);
    input = input_copy;
  }
  output->clear();
  icu::StringByteSink<std::string> sink(output,
                                        /*initialAppendCapacity=*/input.size());
  if (edits != nullptr) {
    edits->reset();
  }
  UErrorCode error_code = UErrorCode::U_ZERO_ERROR;
  normalizer.normalizeUTF8(/*options=*/0, input, sink, edits, error_code);
  ABSL_RETURN_IF_ERROR(
      ProcessErrorCode(::absl::SourceLocation::current(), error_code));
  if (edits != nullptr) {
    edits->copyErrorTo(error_code);
    ABSL_RETURN_IF_ERROR(
        ProcessErrorCode(::absl::SourceLocation::current(), error_code));
  }

  return absl::OkStatus();
}

absl::StatusOr<bool> IsNormalized(const icu::Normalizer2& normalizer,
                                  absl::string_view input) {
  UErrorCode error_code = UErrorCode::U_ZERO_ERROR;
  const bool result = GetNFCNormalizer().isNormalizedUTF8(input, error_code);
  ABSL_RETURN_IF_ERROR(
      ProcessErrorCode(::absl::SourceLocation::current(), error_code));
  return result;
}

}  // namespace

absl::Status Utf8NormalizeToNFC(std::string* input) {
  return Utf8NormalizeToNFC(*input, input);
}

absl::Status Utf8NormalizeToNFC(absl::string_view input, std::string* output,
                                icu::Edits* absl_nullable edits) {
  return Normalize(GetNFCNormalizer(), input, output, edits);
}

absl::Status Utf8NormalizeToNFKC(absl::string_view input, std::string* output,
                                 icu::Edits* absl_nullable edits) {
  return Normalize(GetNFKCNormalizer(), input, output, edits);
}

absl::StatusOr<bool> Utf8IsNFCNormalized(absl::string_view input) {
  return IsNormalized(GetNFCNormalizer(), input);
}

absl::Status Utf8NormalizeToNFD(std::string* input) {
  return Normalize(GetNFDNormalizer(), *input, input, nullptr);
}
}  // namespace subako_nlp
