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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "gloop/util/coding/elias_fano/coding.h"
#include "gloop/util/coding/elias_fano/options.h"
#include "subako_nlp/hamlex/decoders/shrunk_array_element_decoder.h"
#include "subako_nlp/hamlex/sparse_int_to_int_map.lite.fbs.h"

namespace subako_nlp::hamlex {
namespace {

absl::Status ValidateKeysHeaderAndMinSize(absl::Span<const char> keys_span) {
  ABSL_ASSIGN_OR_RETURN(const elias_fano::Options opts,
                        elias_fano::Options::Decode(keys_span));
  if (opts.version() != elias_fano::Options::VERSION3) {
    return absl::InvalidArgumentError(
        "SparseIntToIntMap keys uses unsupported Elias-Fano version");
  }
  if ((opts.index() & ~std::size_t{elias_fano::Options::ALL}) != 0) {
    return absl::InvalidArgumentError(
        "SparseIntToIntMap keys has unknown Elias-Fano index flags");
  }
  if (opts.size() == 0 && (opts.max_value() != 0 || opts.width() != 0)) {
    return absl::InvalidArgumentError(
        "SparseIntToIntMap empty keys has non-zero max_value or width");
  }
  // Check minimum byte length in 64-bit arithmetic before computing `size_t`
  // layout offsets (which could wrap on 32-bit targets), mirroring
  // `elias_fano::Validate()`.
  const std::uint64_t high_bytes = (opts.bits() + 8) / 8;
  const std::uint64_t low_bytes =
      (std::uint64_t{opts.size()} * opts.width() + 7) / 8;
  const std::uint64_t dense_bytes =
      (std::uint64_t{opts.one_dense_size()} + opts.zero_dense_size()) *
      sizeof(elias_fano::internal::DenseEntry);
  const std::uint64_t min_bytes = elias_fano::Options::EncodingLength(opts) +
                                  high_bytes + low_bytes +
                                  std::max<std::uint64_t>(dense_bytes, 7);
  if (keys_span.size() < min_bytes ||
      keys_span.size() < elias_fano::Encoder::MinEncodingBytes(opts)) {
    return absl::InvalidArgumentError(
        "SparseIntToIntMap keys buffer is shorter than Elias-Fano minimum "
        "encoded size");
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<SparseIntToIntMap> SparseIntToIntMap::From(
    const SparseIntToIntMapFb* fb) {
  // O(1) structural checks first, preserving their error codes, then full
  // validation so a truncated buffer is rejected here, not on lookup.
  ABSL_ASSIGN_OR_RETURN(SparseIntToIntMap map, FromPrevalidated(fb));
  ABSL_RETURN_IF_ERROR(Validate(fb));
  return map;
}

absl::StatusOr<SparseIntToIntMap> SparseIntToIntMap::FromPrevalidated(
    const SparseIntToIntMapFb* fb) {
  if (fb == nullptr) {
    return absl::InvalidArgumentError("SparseIntToIntMapFb is null");
  }
  if (fb->keys() == nullptr) {
    return absl::InvalidArgumentError("SparseIntToIntMapFb is missing keys");
  }
  const absl::Span<const char> keys_span(
      reinterpret_cast<const char*>(fb->keys()->data()), fb->keys()->size());
  ABSL_RETURN_IF_ERROR(ValidateKeysHeaderAndMinSize(keys_span));
  ABSL_ASSIGN_OR_RETURN(auto key_decoder, elias_fano::Decoder::Make(keys_span));
  ABSL_ASSIGN_OR_RETURN(
      auto value_decoder,
      ShrunkArrayElementDecoder::FromPrevalidated(fb->values(),
                                                  key_decoder.size()));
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
  ABSL_RETURN_IF_ERROR(elias_fano::Validate(keys_span));
  ABSL_ASSIGN_OR_RETURN(const elias_fano::Options opts,
                        elias_fano::Options::Decode(keys_span));
  return ShrunkArrayElementDecoder::Validate(fb->values(), opts.size());
}

}  // namespace subako_nlp::hamlex
