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

#include "subako_nlp/unicode/icu_edits.h"

#include <string>

#include "absl/base/optimization.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "unicode/edits.h"
#include "unicode/utypes.h"

namespace subako_nlp {

absl::StatusOr<int> MapForward(icu::Edits::Iterator& it, int src) {
  UErrorCode error_code = U_ZERO_ERROR;
  int dest = it.destinationIndexFromSourceIndex(src, error_code);
  if (ABSL_PREDICT_FALSE(U_FAILURE(error_code))) {
    return absl::InternalError(absl::StrCat(
        "destinationIndexFromSourceIndex failed: ", u_errorName(error_code)));
  }
  return dest;
}

absl::StatusOr<int> MapBack(icu::Edits::Iterator& it, int dest) {
  UErrorCode error_code = U_ZERO_ERROR;
  int source = it.sourceIndexFromDestinationIndex(dest, error_code);
  if (ABSL_PREDICT_FALSE(U_FAILURE(error_code))) {
    return absl::InternalError(absl::StrCat(
        "sourceIndexFromDestinationIndex failed: ", u_errorName(error_code)));
  }
  return source;
}

absl::Status AppendEdits(const icu::Edits& source, icu::Edits& target) {
  UErrorCode error_code = U_ZERO_ERROR;
  if (ABSL_PREDICT_FALSE(source.copyErrorTo(error_code))) {
    return absl::InternalError(
        absl::StrCat("Source edits has error: ", u_errorName(error_code)));
  }
  if (ABSL_PREDICT_FALSE(target.copyErrorTo(error_code))) {
    return absl::InternalError(
        absl::StrCat("Target edits has error: ", u_errorName(error_code)));
  }
  if (&target == &source) {
    icu::Edits source_copy = source;
    return AppendEdits(source_copy, target);
  }
  auto iter = source.getFineIterator();
  while (iter.next(error_code)) {
    if (iter.hasChange()) {
      target.addReplace(iter.oldLength(), iter.newLength());
    } else {
      target.addUnchanged(iter.oldLength());
    }
  }
  if (ABSL_PREDICT_FALSE(U_FAILURE(error_code))) {
    return absl::InternalError(
        absl::StrCat("Edits iteration failed: ", u_errorName(error_code)));
  }
  if (ABSL_PREDICT_FALSE(target.copyErrorTo(error_code))) {
    return absl::InternalError(
        absl::StrCat("Failed to append edits: ", u_errorName(error_code)));
  }
  return absl::OkStatus();
}

absl::StatusOr<icu::Edits> ConcatEdits(const icu::Edits& a,
                                       const icu::Edits& b) {
  icu::Edits result = a;
  ABSL_RETURN_IF_ERROR(AppendEdits(b, result));
  return result;
}

absl::StatusOr<icu::Edits> ComposeEdits(const icu::Edits& first,
                                        const icu::Edits& second) {
  UErrorCode error_code = U_ZERO_ERROR;
  if (ABSL_PREDICT_FALSE(first.copyErrorTo(error_code))) {
    return absl::InternalError(absl::StrCat("icu::Edits error in first edits: ",
                                            u_errorName(error_code)));
  }
  if (ABSL_PREDICT_FALSE(second.copyErrorTo(error_code))) {
    return absl::InternalError(absl::StrCat(
        "icu::Edits error in second edits: ", u_errorName(error_code)));
  }
  icu::Edits result;
  result.mergeAndAppend(first, second, error_code);
  if (ABSL_PREDICT_FALSE(U_FAILURE(error_code))) {
    if (error_code == U_ILLEGAL_ARGUMENT_ERROR) {
      return absl::InvalidArgumentError(
          absl::StrCat("Failed to compose edits"));
    }
    return absl::InternalError(
        absl::StrCat("Failed to compose edits: ", u_errorName(error_code)));
  }
  if (ABSL_PREDICT_FALSE(result.copyErrorTo(error_code))) {
    return absl::InternalError(absl::StrCat(
        "icu::Edits error in composed result: ", u_errorName(error_code)));
  }
  return result;
}

std::string EditsDebugString(const icu::Edits& edits) {
  UErrorCode error_code = U_ZERO_ERROR;
  if (edits.copyErrorTo(error_code)) {
    return absl::StrCat("{icu::Edits: ERROR:", u_errorName(error_code), "}");
  }
  std::string output = "{icu::Edits:";
  icu::Edits::Iterator it = edits.getFineIterator();
  while (it.next(error_code)) {
    if (!it.hasChange()) {
      absl::StrAppend(&output, " =", it.oldLength());
    } else if (it.oldLength() == 0) {
      absl::StrAppend(&output, " +", it.newLength());
    } else if (it.newLength() == 0) {
      absl::StrAppend(&output, " -", it.oldLength());
    } else {
      absl::StrAppend(&output, " ", it.oldLength(), "->", it.newLength());
    }
  }
  if (ABSL_PREDICT_FALSE(U_FAILURE(error_code))) {
    absl::StrAppend(&output, " ERROR:", u_errorName(error_code));
  }
  output += '}';
  return output;
}

}  // namespace subako_nlp
