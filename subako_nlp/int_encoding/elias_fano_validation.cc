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

#include "subako_nlp/int_encoding/elias_fano_validation.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "gloop/util/coding/elias_fano/coding.h"
#include "gloop/util/coding/elias_fano/options.h"

namespace subako_nlp {

absl::StatusOr<elias_fano::Options> ValidateEliasFanoHeaderAndMinSize(
    absl::Span<const char> data, absl::string_view context,
    int required_indexes) {
  const absl::StatusOr<elias_fano::Options> opts_or =
      elias_fano::Options::Decode(data);
  if (!opts_or.ok()) {
    return absl::InvalidArgumentError(absl::StrCat(
        context,
        " has invalid Elias-Fano header: ", opts_or.status().message()));
  }
  const elias_fano::Options& opts = *opts_or;
  if (opts.version() != elias_fano::Options::VERSION3) {
    return absl::InvalidArgumentError(
        absl::StrCat(context, " uses unsupported Elias-Fano version"));
  }
  if ((opts.index() & ~std::size_t{elias_fano::Options::ALL}) != 0) {
    return absl::InvalidArgumentError(
        absl::StrCat(context, " has unknown Elias-Fano index flags"));
  }
  if (required_indexes != 0 &&
      opts.bits() > elias_fano::Options::kMaxBitsNoIndex &&
      !opts.has_index(required_indexes)) {
    return absl::InvalidArgumentError(
        absl::StrCat(context, " is missing required Elias-Fano index flags (",
                     required_indexes, ")"));
  }
  if (opts.size() == 0 && (opts.max_value() != 0 || opts.width() != 0)) {
    return absl::InvalidArgumentError(
        absl::StrCat(context, " empty array has non-zero max_value or width"));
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
  if (data.size() < min_bytes ||
      data.size() < elias_fano::Encoder::MinEncodingBytes(opts)) {
    return absl::InvalidArgumentError(absl::StrCat(
        context, " buffer is shorter than Elias-Fano minimum encoded size"));
  }
  return opts;
}

}  // namespace subako_nlp
