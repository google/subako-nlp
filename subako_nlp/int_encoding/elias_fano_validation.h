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

#ifndef SUBAKO_NLP_INT_ENCODING_ELIAS_FANO_VALIDATION_H_
#define SUBAKO_NLP_INT_ENCODING_ELIAS_FANO_VALIDATION_H_

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "gloop/util/coding/elias_fano/options.h"

namespace subako_nlp {

// Validates the Elias-Fano header, version (`VERSION3`), index flags, empty
// array invariants, and minimum buffer size in 64-bit arithmetic, returning
// the decoded `elias_fano::Options` on success. When `required_indexes` is
// non-zero and `opts.bits() > elias_fano::Options::kMaxBitsNoIndex`, requires
// all bits in `required_indexes` (e.g. `elias_fano::Options::ONES` or
// `elias_fano::Options::ZEROS`) to be set.
//
// Complexity: O(1) time and O(1) space. Does not scan bitvectors or dense /
// sparse index tables; call `elias_fano::Validate()` for full linear
// validation of untrusted payloads.
absl::StatusOr<elias_fano::Options> ValidateEliasFanoHeaderAndMinSize(
    absl::Span<const char> data,
    absl::string_view context = "Elias-Fano buffer",
    int required_indexes = elias_fano::Options::NONE);

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_INT_ENCODING_ELIAS_FANO_VALIDATION_H_
