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

#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "gloop/util/coding/elias_fano/coding.h"
#include "subako_nlp/hamlex/decoders/shrunk_array_element_decoder.h"
#include "subako_nlp/hamlex/sparse_int_to_int_map.lite.fbs.h"

namespace subako_nlp::hamlex {

absl::StatusOr<SparseIntToIntMap> SparseIntToIntMap::From(
    const SparseIntToIntMapFb* fb) {
  ABSL_ASSIGN_OR_RETURN(auto key_decoder,
                        elias_fano::Decoder::Make(absl::MakeSpan(
                            reinterpret_cast<const char*>(fb->keys()->data()),
                            fb->keys()->size())));
  return SparseIntToIntMap(std::move(key_decoder),
                           ShrunkArrayElementDecoder{fb->values()});
}

}  // namespace subako_nlp::hamlex
