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

#ifndef SUBAKO_NLP_UNICODE_ICU_EDITS_H_
#define SUBAKO_NLP_UNICODE_ICU_EDITS_H_

#include <string>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "unicode/edits.h"

namespace subako_nlp {

// Maps a source index to destination index using the given edits iterator.
// Returns an error if the underlying ICU operation fails.
absl::StatusOr<int> MapForward(icu::Edits::Iterator& it, int src);

// Maps a destination index back to source index using the given edits iterator.
// Returns an error if the underlying ICU operation fails.
absl::StatusOr<int> MapBack(icu::Edits::Iterator& it, int dest);

// Appends all edits from `source` onto `target`.
// Returns an error if either `source` has an error or adding edits to `target`
// fails.
//
// If append string `b` to string `a` (`a.append(b)`), then the corresponding
// edits should be appended as `AppendEdits(b_edits, a_edits)`.
//
// Note that the order of arguments is reversed compared to `absl::StrAppend`.
absl::Status AppendEdits(const icu::Edits& source, icu::Edits& target);

// Concatenates `a` and `b` and returns the resulting edits.
// The resulting edits represent the edits of the string `a + b`.
absl::StatusOr<icu::Edits> ConcatEdits(const icu::Edits& a,
                                       const icu::Edits& b);

// Composes two edit sequences: `first` (A -> A') followed by `second` (A' ->
// A''). The result represents the combined transformation (A -> A''). Returns
// an error if the edit sequences are inconsistent or have errors.
absl::StatusOr<icu::Edits> ComposeEdits(const icu::Edits& first,
                                        const icu::Edits& second);

// Returns a human-readable debug string representation of the edits
// (e.g. "{icu::Edits: =3 2->4}" or "{icu::Edits: +2}").
std::string EditsDebugString(const icu::Edits& edits);

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_UNICODE_ICU_EDITS_H_
