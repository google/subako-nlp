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

#include "subako_nlp/hamlex/sparse_int_to_int_map.h"

#include <utility>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "gloop/util/coding/elias_fano/coding.h"
#include "gloop/util/coding/elias_fano/options.h"
#include "subako_nlp/hamlex/decoders/shrunk_array_element_decoder.h"
#include "subako_nlp/hamlex/sparse_int_to_int_map.lite.fbs.h"
#include "subako_nlp/int_encoding/elias_fano_validation.h"

namespace subako_nlp::hamlex {

absl::StatusOr<SparseIntToIntMap> SparseIntToIntMap::From(
    const SparseIntToIntMapFb* fb) {
  if (fb == nullptr) {
    return absl::InvalidArgumentError("SparseIntToIntMapFb is null");
  }
  if (fb->keys() == nullptr) {
    return absl::InvalidArgumentError("SparseIntToIntMapFb is missing keys");
  }
  const absl::Span<const char> keys_span(
      reinterpret_cast<const char*>(fb->keys()->data()), fb->keys()->size());
  ABSL_RETURN_IF_ERROR(
      ValidateEliasFanoHeaderAndMinSize(keys_span, "SparseIntToIntMap keys",
                                        elias_fano::Options::ZEROS)
          .status());
  ABSL_ASSIGN_OR_RETURN(auto key_decoder, elias_fano::Decoder::Make(keys_span));
  ABSL_ASSIGN_OR_RETURN(auto value_decoder,
                        ShrunkArrayElementDecoder::From(fb->values()));
  return SparseIntToIntMap(std::move(key_decoder), std::move(value_decoder));
}

absl::Status SparseIntToIntMap::Validate(const SparseIntToIntMapFb* fb) {
  if (fb == nullptr) {
    return absl::InvalidArgumentError("SparseIntToIntMapFb is null");
  }
  if (fb->keys() == nullptr) {
    return absl::InvalidArgumentError("SparseIntToIntMapFb is missing keys");
  }
  const absl::Span<const char> keys_span(
      reinterpret_cast<const char*>(fb->keys()->data()), fb->keys()->size());
  ABSL_ASSIGN_OR_RETURN(
      const elias_fano::Options opts,
      ValidateEliasFanoHeaderAndMinSize(keys_span, "SparseIntToIntMap keys",
                                        elias_fano::Options::ZEROS));
  ABSL_RETURN_IF_ERROR(elias_fano::Validate(keys_span));
  return ShrunkArrayElementDecoder::Validate(fb->values(), opts.size());
}

}  // namespace subako_nlp::hamlex
