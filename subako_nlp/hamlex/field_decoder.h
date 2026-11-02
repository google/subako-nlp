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

#ifndef SUBAKO_NLP_HAMLEX_FIELD_DECODER_H_
#define SUBAKO_NLP_HAMLEX_FIELD_DECODER_H_

#include <cstddef>
#include <cstdint>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

#include "absl/status/status.h"
#include "absl/status/status_builder.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/utility/utility.h"
#include "subako_nlp/hamlex/field_id.h"

namespace subako_nlp::hamlex {

// A descriptor containing the field ID and its decoder type.
//
// Requirements for `DecoderType`:
// 1. Has the `DecoderType::value_type` type alias for the decoded value type.
// 2. Has a function with the following signature:
//
//        value_type Decode(absl::string_view *data) const;
//
//    The function must consume the decoded prefix of `data`.
template <FieldId Id, typename DecoderType>
struct FieldDecoder {
  static_assert(Id <= kMaxFieldId, "Field ID too large");
  static constexpr FieldId kId = Id;
  using decoder_type = DecoderType;
};

namespace field_decoder_internal {

template <typename FieldDecoderT>
using get_decoder_type = typename FieldDecoderT::decoder_type;

template <typename FieldDecoderT>
using get_value_type = typename get_decoder_type<FieldDecoderT>::value_type;

template <typename Tuple, std::size_t... I>
constexpr auto get_value_type_variant_impl(absl::index_sequence<I...>) -> auto {
  using Variant =
      std::variant<get_value_type<std::tuple_element_t<I, Tuple>>...>;
  return Variant();
}

template <typename... FieldDecoders>
using get_value_type_variant =
    decltype(get_value_type_variant_impl<std::tuple<FieldDecoders...>>(
        absl::index_sequence_for<FieldDecoders...>{}));

}  // namespace field_decoder_internal

// Decodes fields using the decoder types associated with the given IDs.
// The template argument must be a sequence of `FieldDecoder`.
// The IDs and decoder types of `FieldDecoders` must be unique in the given
// sequence.
template <typename... FieldDecoders>
class FieldsDecoder
    : std::tuple<field_decoder_internal::get_decoder_type<FieldDecoders>...> {
  using tuple_type =
      std::tuple<field_decoder_internal::get_decoder_type<FieldDecoders>...>;

 public:
  using tuple_type::tuple_type;
  using value_type =
      field_decoder_internal::get_value_type_variant<FieldDecoders...>;

  // Decodes a single field with the given ID from `data`.
  // The return type is a variant of all the decoder value types plus a
  // monostate. Returns `monostate` if the given `id` is not associated with any
  // decoder type.
  absl::StatusOr<value_type> Decode(FieldId id, absl::string_view& data) const {
    absl::StatusOr<value_type> ret;
    DoDecode<std::tuple<FieldDecoders...>>(
        id, data, &ret, absl::index_sequence_for<FieldDecoders...>{});
    return ret;
  }

 private:
  template <typename Tuple, std::size_t... I>
  void DoDecode(FieldId id, absl::string_view& data,
                absl::StatusOr<value_type>* ret,
                absl::index_sequence<I...>) const {
    const bool found = ((id == std::tuple_element_t<I, Tuple>::kId &&
                         (*ret = std::get<I>(*this).Decode(data), true)) ||
                        ...);
    if (!found) {
      *ret = absl::StatusBuilder(absl::StatusCode::kInvalidArgument)
             << "Unknown field ID " << id;
    }
  }
};

// Wraps a decoder to decode to the given wrapper value type.
template <typename UnderlyingDecoder, typename WrappedValueType>
class DecoderTypeAlias : UnderlyingDecoder {
 public:
  using value_type = WrappedValueType;
  using UnderlyingDecoder::UnderlyingDecoder;

  explicit DecoderTypeAlias(UnderlyingDecoder&& other) noexcept
      : UnderlyingDecoder(std::move(other)) {}

  value_type Decode(absl::string_view& data) const {
    return value_type{UnderlyingDecoder::Decode(data)};
  }
};

}  // namespace subako_nlp::hamlex

#endif  // SUBAKO_NLP_HAMLEX_FIELD_DECODER_H_
