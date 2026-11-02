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

#ifndef SUBAKO_NLP_HAMLEX_BUILDER_FIELD_ENCODER_H_
#define SUBAKO_NLP_HAMLEX_BUILDER_FIELD_ENCODER_H_

#include <string>

#include "absl/status/status.h"
#include "subako_nlp/hamlex/builder/fields_mask_encoder.h"
#include "subako_nlp/hamlex/field_id.h"

namespace subako_nlp::hamlex {

// A descriptor containing the field ID and its encoder type.
//
// Requirements for `EncoderType`:
// 1. Has the `EncoderType::value_type` type alias for the encoded value type.
// 2. Has the functions with the following signature:
//
//        absl::Status Encode(const value_type &, std::string &out) const;
//
template <FieldId Id, typename EncoderType>
struct FieldEncoder {
  static_assert(Id <= kMaxFieldId, "Field ID too large");
  static constexpr FieldId kId = Id;
  using encoder_type = EncoderType;
  using value_type = typename EncoderType::value_type;
};

namespace field_encoder_internal {

template <typename FieldEncoderT>
using get_encoder_type = typename FieldEncoderT::encoder_type;

// Encodes a single field and updates the fields mask.
template <typename FieldEncoderT>
class EncoderWithId {
 public:
  using encoder_type = typename FieldEncoderT::encoder_type;
  using value_type = typename FieldEncoderT::value_type;

  explicit EncoderWithId(encoder_type&& encoder)
      : encoder_(std::move(encoder)) {}

  absl::Status Encode(const value_type& value, FieldsMaskEncoder& mask_encoder,
                      std::string& encoded_value) const {
    mask_encoder.Set(FieldEncoderT::kId);
    return encoder_.Encode(value, encoded_value);
  }

 private:
  encoder_type encoder_;
};

}  // namespace field_encoder_internal

// Encodes fields using the encoder types associated with the given IDs.
// The template argument must be a sequence of `FieldEncoder`.
// The IDs and encoder types of `FieldEncoders` must be unique in the given
// sequence.
template <typename... FieldEncoders>
class FieldsEncoder
    : public field_encoder_internal::EncoderWithId<FieldEncoders>... {
 public:
  using field_encoder_internal::EncoderWithId<FieldEncoders>::Encode...;

  explicit FieldsEncoder(
      field_encoder_internal::get_encoder_type<FieldEncoders>&&... encoders)
      : field_encoder_internal::EncoderWithId<FieldEncoders>(
            std::move(encoders))... {}
};

namespace field_encoder_internal {

// Provides the shared fields encoder for virtual inheritance.
template <typename... FieldEncoders>
struct FieldsEncoderProvider {
  const FieldsEncoder<FieldEncoders...>* fields_encoder;
};

// Provides the shared mask encoder for virtual inheritance.
struct MaskEncoderProvider {
  FieldsMaskEncoder mask_encoder;
};

// Provides the `Encode` method for a single field in the entry.
template <typename EncoderT, typename... FieldEncoders>
class EntryFieldEncoder : virtual protected MaskEncoderProvider,
                          virtual FieldsEncoderProvider<FieldEncoders...> {
 public:
  using value_type = typename EncoderT::value_type;

  absl::Status Encode(const value_type& value) {
    return this->fields_encoder->Encode(value, this->mask_encoder,
                                        encoded_value_);
  }

  const std::string& encoded_value() const { return encoded_value_; }

 private:
  std::string encoded_value_;
};

}  // namespace field_encoder_internal

// Encodes fields using the encoder types associated with the given IDs for a
// single entry. The template argument must be a sequence of `FieldEncoder`. The
// IDs and encoder types of `FieldEncoders` must be unique in the given
// sequence.
//
// The data is appended to the given buffer on destruction.
template <typename... FieldEncoders>
class EntryEncoder
    : virtual field_encoder_internal::FieldsEncoderProvider<FieldEncoders...>,
      virtual public field_encoder_internal::EntryFieldEncoder<
          field_encoder_internal::get_encoder_type<FieldEncoders>,
          FieldEncoders...>... {
 public:
  using field_encoder_internal::EntryFieldEncoder<
      field_encoder_internal::get_encoder_type<FieldEncoders>,
      FieldEncoders...>::Encode...;

  explicit EntryEncoder(const FieldsEncoder<FieldEncoders...>* encoder,
                        std::string* out)
      : field_encoder_internal::FieldsEncoderProvider<FieldEncoders...>{
            encoder},
        field_encoder_internal::MaskEncoderProvider{},
        out_(*out) {}

  ~EntryEncoder() {
    this->mask_encoder.Encode(out_);
    ((this->mask_encoder.IsSet(FieldEncoders::kId) &&
      (out_.append(this->field_encoder_internal::EntryFieldEncoder<
                   field_encoder_internal::get_encoder_type<FieldEncoders>,
                   FieldEncoders...>::encoded_value()),
       true)),
     ...);
  }

 private:
  std::string& out_;
};

template <typename... FieldEncoders>
EntryEncoder(const FieldsEncoder<FieldEncoders...>* fields_encoder,
             std::string* out) -> EntryEncoder<FieldEncoders...>;

// Wraps a encoder to encode the given wrapper value type.
//
// The `WrappedValueType` must have a public
// `UnderlyingEncoder::value_type value;` member.
template <typename UnderlyingEncoder, typename WrappedValueType>
class EncoderTypeAlias : UnderlyingEncoder {
 public:
  using value_type = WrappedValueType;
  using UnderlyingEncoder::UnderlyingEncoder;

  explicit EncoderTypeAlias(UnderlyingEncoder&& other) noexcept
      : UnderlyingEncoder(std::move(other)) {}

  absl::Status Encode(const value_type& value, std::string& out) const {
    return UnderlyingEncoder::Encode(value.value, out);
  }
};

}  // namespace subako_nlp::hamlex

#endif  // SUBAKO_NLP_HAMLEX_BUILDER_FIELD_ENCODER_H_
