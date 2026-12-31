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

#include "subako_nlp/hamlex/list_offsets.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "flatbuffers/vector.h"
#include "gloop/util/coding/elias_fano/coding.h"
#include "gloop/util/coding/elias_fano/options.h"
#include "subako_nlp/int_encoding/elias_fano_validation.h"

namespace subako_nlp::hamlex {
namespace {

absl::Status ValidateListOffsetsHeader(absl::Span<const char> data_span) {
  ABSL_ASSIGN_OR_RETURN(
      const elias_fano::Options opts,
      ValidateEliasFanoHeaderAndMinSize(data_span, "ListOffsets",
                                        elias_fano::Options::ONES));
  if (opts.size() == 0) {
    return absl::InvalidArgumentError(
        "ListOffsets must contain at least one offset");
  }
  if constexpr (sizeof(std::size_t) < sizeof(std::uint64_t)) {
    if (opts.max_value() > std::numeric_limits<std::size_t>::max()) {
      return absl::InvalidArgumentError(
          "ListOffsets offset exceeds platform size_t maximum");
    }
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<ListOffsets> ListOffsets::From(
    const flatbuffers::Vector<uint8_t>* elias_fano_data) {
  if (elias_fano_data == nullptr) {
    return absl::InvalidArgumentError("ListOffsets elias_fano_data is null");
  }
  return From(
      absl::string_view(reinterpret_cast<const char*>(elias_fano_data->data()),
                        elias_fano_data->size()));
}

absl::StatusOr<ListOffsets> ListOffsets::From(
    absl::string_view elias_fano_data) {
  const absl::Span<const char> data_span = absl::MakeSpan(elias_fano_data);
  ABSL_RETURN_IF_ERROR(ValidateListOffsetsHeader(data_span));
  ABSL_ASSIGN_OR_RETURN(auto decoder, elias_fano::Decoder::Make(data_span));
  return ListOffsets(std::move(decoder));
}

absl::Status ListOffsets::Validate(
    const flatbuffers::Vector<uint8_t>* elias_fano_data) {
  if (elias_fano_data == nullptr) {
    return absl::InvalidArgumentError("ListOffsets elias_fano_data is null");
  }
  return Validate(
      absl::string_view(reinterpret_cast<const char*>(elias_fano_data->data()),
                        elias_fano_data->size()));
}

absl::Status ListOffsets::Validate(absl::string_view elias_fano_data) {
  const absl::Span<const char> data_span = absl::MakeSpan(elias_fano_data);
  ABSL_RETURN_IF_ERROR(ValidateListOffsetsHeader(data_span));
  return elias_fano::Validate(data_span);
}

}  // namespace subako_nlp::hamlex
