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

#ifndef SUBAKO_NLP_HAMLEX_DECODERS_SMALL_STRING_VECTOR_ELEMENT_DECODER_H_
#define SUBAKO_NLP_HAMLEX_DECODERS_SMALL_STRING_VECTOR_ELEMENT_DECODER_H_

#include <cstdint>

#include "absl/strings/string_view.h"
#include "flatbuffers/flatbuffers.h"
#include "subako_nlp/hamlex/decoders/small_string_vector.lite.fbs.h"
#include "subako_nlp/hamlex/decoders/varint32_decoder.h"

namespace subako_nlp::hamlex {

// Decodes an element in a `SmallStringVectorFb` from its index.
//
// Expects the value to be encoded as a single-byte index into the
// strings vector.
//
// See ./small_string_vector.fbs for format information.
class SmallStringVectorUint8ElementDecoder {
 public:
  using value_type = absl::string_view;

  // `data` must outlive this class.
  explicit SmallStringVectorUint8ElementDecoder(const SmallStringVectorFb* fb)
      : offsets_(fb->offsets()),
        data_(reinterpret_cast<const char*>(fb->strings()->data())) {}

  // Decodes the string view encoded as a single byte index from `data`.
  //
  // If `offset` is given, adds the `offset` to the index before lookup.
  absl::string_view Decode(absl::string_view& data, int offset = 0) const {
    return GetSymbol(GetIndex(data) + offset);
  }

  // Reads the single byte index at the front of `data` and removes it from
  // `data`.
  std::uint8_t GetIndex(absl::string_view& data) const {
    const auto index = static_cast<std::uint8_t>(data[0]);
    data.remove_prefix(1);
    return index;
  }

  // Returns the string at the given index.
  absl::string_view GetSymbol(std::uint8_t index) const {
    const std::uint16_t offset = (*offsets_)[index];
    const std::uint16_t next_offset = (*offsets_)[index + 1];
    return absl::string_view{
        data_ + offset,
        static_cast<absl::string_view::size_type>(next_offset - offset)};
  }

 private:
  const flatbuffers::Vector<std::uint16_t>* offsets_;
  const char* data_;
};

// Decodes an element in a `SmallStringVectorFb` from its index.
//
// Expects the value to be encoded as a varint32 index into the
// strings vector.
//
// See ./small_string_vector.fbs for format information.
class SmallStringVectorVarint32ElementDecoder {
 public:
  using value_type = absl::string_view;

  // `data` must outlive this class.
  explicit SmallStringVectorVarint32ElementDecoder(
      const SmallStringVectorFb* fb)
      : offsets_(fb->offsets()),
        data_(reinterpret_cast<const char*>(fb->strings()->data())) {}

  // Decodes the string view encoded as a varint index from `data`.
  //
  // If `offset` is given, adds the `offset` to the index before lookup.
  absl::string_view Decode(absl::string_view& data, int offset = 0) const {
    return GetSymbol(GetIndex(data) + offset);
  }

  // Reads the varint index at the front of `data` and removes it from `data`.
  std::uint32_t GetIndex(absl::string_view& data) const {
    return Varint32Decoder{}.Decode(data);
  }

  // Returns the string at the given index.
  absl::string_view GetSymbol(std::uint32_t index) const {
    const std::uint16_t offset = (*offsets_)[index];
    const std::uint16_t next_offset = (*offsets_)[index + 1];
    return absl::string_view{
        data_ + offset,
        static_cast<absl::string_view::size_type>(next_offset - offset)};
  }

 private:
  const flatbuffers::Vector<std::uint16_t>* offsets_;
  const char* data_;
};

}  // namespace subako_nlp::hamlex

#endif  // SUBAKO_NLP_HAMLEX_DECODERS_SMALL_STRING_VECTOR_ELEMENT_DECODER_H_
