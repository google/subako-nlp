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

#ifndef SUBAKO_NLP_HAMLEX_DECODERS_SHRUNK_ARRAY_ELEMENT_DECODER_H_
#define SUBAKO_NLP_HAMLEX_DECODERS_SHRUNK_ARRAY_ELEMENT_DECODER_H_

#include <cstddef>
#include <memory>

#include "gloop/util/coding/shrunk-array.h"
#include "subako_nlp/hamlex/decoders/shrunk_array.lite.fbs.h"
#include "subako_nlp/hamlex/decoders/varint32_decoder.h"

namespace subako_nlp::hamlex {

// Decodes an element of a `ShrunkArray` from its varint32-encoded index.
class ShrunkArrayElementDecoder {
 public:
  using value_type = std::uint64_t;

  // `data` must not be null and must outlive this decoder.
  explicit ShrunkArrayElementDecoder(const ShrunkArrayFb* data)
      : reader_(::ShrunkArray::UnalignedLittleEndianReader::New()) {
    reader_->Bind(data->array() != nullptr ? data->array()->Data() : nullptr,
                  data->key()->data()->Data());
  }

  std::uint64_t Decode(absl::string_view& data) const {
    return (*this)[Varint32Decoder{}.Decode(data)];
  }

  std::uint64_t operator[](std::size_t index) const {
    return reader_->SharedGet(index);
  }

 private:
  std::unique_ptr<::ShrunkArray::UnalignedLittleEndianReader> reader_;
};

}  // namespace subako_nlp::hamlex

#endif  // SUBAKO_NLP_HAMLEX_DECODERS_SHRUNK_ARRAY_ELEMENT_DECODER_H_
