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
#include <cstdint>
#include <memory>
#include <optional>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "gloop/util/coding/shrunk-array.h"
#include "subako_nlp/hamlex/decoders/shrunk_array.lite.fbs.h"
#include "subako_nlp/hamlex/decoders/varint32_decoder.h"

namespace subako_nlp::hamlex {

// Decodes an element of a `ShrunkArray` from its varint32-encoded index.
class ShrunkArrayElementDecoder {
 public:
  using value_type = std::uint64_t;

  // Validates `data` using `ShrunkArray::ValidateUnalignedLittleEndian()`.
  //
  // Without `raw_size` (or `*raw_size == 0`), validates decode-key invariants,
  // lexicon bounds, and first-element / first-block-header bounds in O(1) time
  // so `Bind()` will not abort and a non-zero decode key cannot pair with an
  // empty buffer. With `raw_size`, also validates index blocks, main-section
  // bounds, and lexicon-3 indices for `[0, *raw_size)` (O(1) for non-indexed
  // arrays without lexicon-3 scans, O(*raw_size / 128) for indexed arrays, or
  // O(*raw_size) when lexicon-3 indices need scanning).
  static absl::Status Validate(
      const ShrunkArrayFb* data,
      std::optional<std::size_t> raw_size = std::nullopt) {
    if (data == nullptr) {
      return absl::InvalidArgumentError("ShrunkArrayFb is null");
    }
    if (data->key() == nullptr || data->key()->data() == nullptr) {
      return absl::InvalidArgumentError("ShrunkArrayFb is missing key");
    }
    const absl::Span<const char> key_span(
        reinterpret_cast<const char*>(data->key()->data()->Data()),
        data->key()->data()->size());
    const absl::Span<const char> array_span =
        data->array() != nullptr
            ? absl::MakeConstSpan(
                  reinterpret_cast<const char*>(data->array()->Data()),
                  data->array()->size())
            : absl::Span<const char>{};
    return ::ShrunkArray::ValidateUnalignedLittleEndian(array_span, key_span,
                                                        raw_size);
  }

  // Runs O(1) structural validation (`Validate(data)` without `raw_size`) and
  // returns a bound decoder. This alone does NOT establish that reads over
  // any particular index range stay in bounds (e.g. a truncated `array` can
  // pass), so it is only suitable for trusted data or data already checked
  // with `Validate(data, raw_size)`. Prefer `From(data, raw_size)` for
  // untrusted input. `data` must outlive the returned decoder.
  static absl::StatusOr<ShrunkArrayElementDecoder> From(
      const ShrunkArrayFb* data) {
    if (const absl::Status status = Validate(data); !status.ok()) {
      return status;
    }
    return ShrunkArrayElementDecoder(data, std::nullopt);
  }

  // Validates `data` for reads over `[0, raw_size)` (see `Validate()`) and
  // returns a bound decoder that bounds-checks indices against `raw_size`.
  // This is the safe entry point for untrusted input when the element count
  // is known. `data` must outlive the returned decoder.
  static absl::StatusOr<ShrunkArrayElementDecoder> From(
      const ShrunkArrayFb* data, std::size_t raw_size) {
    if (const absl::Status status = Validate(data, raw_size); !status.ok()) {
      return status;
    }
    return ShrunkArrayElementDecoder(data, raw_size);
  }

  // Like `From(data, raw_size)`, but only runs O(1) structural validation.
  // Precondition: `Validate(data, raw_size)` has already succeeded for this
  // exact `data`, or `data` is trusted. Indices are still bounds-checked
  // against `raw_size`. `data` must outlive the returned decoder.
  static absl::StatusOr<ShrunkArrayElementDecoder> FromPrevalidated(
      const ShrunkArrayFb* data, std::size_t raw_size) {
    if (const absl::Status status = Validate(data); !status.ok()) {
      return status;
    }
    return ShrunkArrayElementDecoder(data, raw_size);
  }

  // Prefer `From()` to validate `data` and avoid fatal `CHECK` aborts in
  // `ShrunkArray::UnalignedLittleEndianReader::Bind()`.
  // `data` must not be null and must outlive this decoder.
  explicit ShrunkArrayElementDecoder(const ShrunkArrayFb* data)
      : ShrunkArrayElementDecoder(data, std::nullopt) {}

  // Element count passed to `From(data, raw_size)` /
  // `FromPrevalidated(data, raw_size)`, if any.
  std::optional<std::size_t> size() const { return size_; }

  std::uint64_t Decode(absl::string_view& data) const {
    return (*this)[Varint32Decoder{}.Decode(data)];
  }

  std::uint64_t operator[](std::size_t index) const {
    if (size_.has_value()) {
      CHECK_LT(index, *size_) << "ShrunkArrayElementDecoder index out of range";
    }
    return reader_->SharedGet(index);
  }

 private:
  ShrunkArrayElementDecoder(const ShrunkArrayFb* data,
                            std::optional<std::size_t> size)
      : reader_(::ShrunkArray::UnalignedLittleEndianReader::New()),
        size_(size) {
    reader_->Bind(data->array() != nullptr ? data->array()->Data() : nullptr,
                  data->key()->data()->Data());
  }

  std::unique_ptr<::ShrunkArray::UnalignedLittleEndianReader> reader_;
  std::optional<std::size_t> size_;
};

}  // namespace subako_nlp::hamlex

#endif  // SUBAKO_NLP_HAMLEX_DECODERS_SHRUNK_ARRAY_ELEMENT_DECODER_H_
