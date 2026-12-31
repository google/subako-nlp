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

#include "subako_nlp/structured_perceptron/feature_indexer.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "absl/functional/function_ref.h"
#include "absl/numeric/bits.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "flatbuffers/base.h"
#include "flatbuffers/vector.h"
#include "gloop/strings/numbers.h"
#include "gloop/util/coding/elias_fano/coding.h"
#include "gloop/util/coding/elias_fano/options.h"
#include "gloop/util/status/ret_check.h"
#include "subako_nlp/int_encoding/elias_fano_validation.h"
#include "subako_nlp/structured_perceptron/feature.h"
#include "subako_nlp/structured_perceptron/feature_indexer.lite.fbs.h"

namespace subako_nlp {

namespace {

// Uncached `FeatureIndexer` implementation that resolves every fingerprint
// directly via the Elias-Fano key decoder.
class FeatureIndexerImpl final : public FeatureIndexer {
 public:
  explicit FeatureIndexerImpl(const FeatureIndexerData* feature_indexer_data)
      : FeatureIndexer(feature_indexer_data) {}

  // Returns IndexedFloatFeature::kInvalidIndex if the key is unknown.
  IndexedFloatFeature::IndexType idFromFingerprint(
      IndexedFloatFeature::IndexType fp) const override {
    return LookupDecoder(fp);
  }
};

// `FeatureIndexer` implementation fronted by a 2-way set-associative static
// lookup cache. Each 16-byte bucket holds 2 `FeatureLookupCacheEntry` slots
// selected by Fibonacci hashing (`(fp * hash_multiplier) >> shift`). Empty
// slots use `fp == 0` as a sentinel, so `fp == 0` always bypasses the cache
// and falls through to Elias-Fano.
class CachedFeatureIndexerImpl final : public FeatureIndexer {
 public:
  explicit CachedFeatureIndexerImpl(
      const FeatureIndexerData* feature_indexer_data)
      : FeatureIndexer(feature_indexer_data) {
    if (status().ok()) {
      const FeatureLookupCache* lookup_cache =
          this->feature_indexer_data()->lookup_cache();
      const auto* entries = lookup_cache->entries();
      const std::size_t num_buckets = entries->size() / 2;
      cache_entries_ =
          reinterpret_cast<const FeatureLookupCacheEntry*>(entries->Data());
      cache_hash_multiplier_ = lookup_cache->hash_multiplier();
      cache_hash_shift_ =
          static_cast<std::uint8_t>(32 - absl::countr_zero(num_buckets));
    }
  }

  IndexedFloatFeature::IndexType idFromFingerprint(
      IndexedFloatFeature::IndexType fp) const override {
    if (fp != 0) {
      const std::uint32_t hashed = fp * cache_hash_multiplier_;
      // Widen to uint64_t so shifting by 32 when num_buckets == 1 avoids UB.
      const FeatureLookupCacheEntry* bucket =
          cache_entries_ + (static_cast<std::size_t>(std::uint64_t{hashed} >>
                                                     cache_hash_shift_) *
                            2);
      if (bucket[0].fingerprint() == fp) return bucket[0].id();
      if (bucket[1].fingerprint() == fp) return bucket[1].id();
    }
    return LookupDecoder(fp);
  }

 private:
  const FeatureLookupCacheEntry* cache_entries_ = nullptr;
  std::uint32_t cache_hash_multiplier_ = 0;
  std::uint8_t cache_hash_shift_ = 0;
};

}  // namespace

// static
std::unique_ptr<FeatureIndexer> FeatureIndexer::New(
    const FeatureIndexerData* feature_indexer_data) {
  if (feature_indexer_data != nullptr &&
      feature_indexer_data->lookup_cache() != nullptr) {
    return std::make_unique<CachedFeatureIndexerImpl>(feature_indexer_data);
  }
  return std::make_unique<FeatureIndexerImpl>(feature_indexer_data);
}

namespace {

bool IsValidHashFunction(FeatureIndexerHashFunction hash_fn) {
  switch (hash_fn) {
    case FeatureIndexerHashFunction::FARMHASH32:
    case FeatureIndexerHashFunction::XXHASH32:
    case FeatureIndexerHashFunction::XXHASH3_32:
      return true;
  }
  return false;
}

absl::Status ValidateWeights(const FeatureIndexerData& fi_data,
                             std::size_t num_keys) {
  switch (fi_data.weights_type()) {
    case FeatureWeightsData::FeatureWeightsFloats: {
      const auto* data = fi_data.weights_as_FeatureWeightsFloats();
      if (data == nullptr || data->weights() == nullptr) {
        return absl::InvalidArgumentError(
            "FeatureWeightsFloats weights is null");
      }
      RET_CHECK_EQ(data->weights()->size(), num_keys);
      return absl::OkStatus();
    }
    case FeatureWeightsData::FeatureWeightsQuantizedFixed8: {
      const auto* data = fi_data.weights_as_FeatureWeightsQuantizedFixed8();
      if (data == nullptr || data->weight_indices() == nullptr ||
          data->codebook() == nullptr) {
        return absl::InvalidArgumentError(
            "FeatureWeightsQuantizedFixed8 weight_indices or codebook is null");
      }
      RET_CHECK_EQ(data->weight_indices()->size(), num_keys);
      RET_CHECK_LE(data->codebook()->size(), 1u << 8);
      if (num_keys > 0 && data->codebook()->empty()) {
        return absl::InvalidArgumentError(
            "FeatureWeightsQuantizedFixed8 codebook is empty for non-empty "
            "weights");
      }
      return absl::OkStatus();
    }
    case FeatureWeightsData::FeatureWeightsQuantizedFixed16: {
      const auto* data = fi_data.weights_as_FeatureWeightsQuantizedFixed16();
      if (data == nullptr || data->weight_indices() == nullptr ||
          data->codebook() == nullptr) {
        return absl::InvalidArgumentError(
            "FeatureWeightsQuantizedFixed16 weight_indices or codebook is "
            "null");
      }
      RET_CHECK_EQ(data->weight_indices()->size(), num_keys);
      RET_CHECK_LE(data->codebook()->size(), 1u << 16);
      if (num_keys > 0 && data->codebook()->empty()) {
        return absl::InvalidArgumentError(
            "FeatureWeightsQuantizedFixed16 codebook is empty for non-empty "
            "weights");
      }
      return absl::OkStatus();
    }
    case FeatureWeightsData::NONE:
      return absl::InvalidArgumentError("weights_data type is NONE");
  }
  return absl::InvalidArgumentError(
      absl::StrCat("Unsupported weights_data type: ",
                   static_cast<int>(fi_data.weights_type())));
}

absl::Status ValidateFiniteFloats(const flatbuffers::Vector<float>* values,
                                  absl::string_view label) {
  static_assert(sizeof(float) == sizeof(std::uint32_t));
  // Inspect raw little-endian IEEE-754 exponent bits rather than calling
  // `std::isfinite()` so `-ffast-math` / `-ffinite-math-only` cannot fold the
  // check away and signaling NaNs are not loaded into FP registers.
  const std::uint8_t* raw = values->Data();
  for (std::uint32_t i = 0; i < values->size(); ++i) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, raw + std::size_t{i} * sizeof(bits), sizeof(bits));
    if ((flatbuffers::EndianScalar(bits) & 0x7f800000u) == 0x7f800000u) {
      return absl::InvalidArgumentError(
          absl::StrCat(label, " contains non-finite value at index ", i));
    }
  }
  return absl::OkStatus();
}

template <typename T>
absl::Status ValidateQuantizedWeightIndices(const T* data,
                                            std::size_t max_codebook_size) {
  const std::size_t codebook_size = data->codebook()->size();
  if (codebook_size >= max_codebook_size) {
    return absl::OkStatus();
  }
  for (const auto weight_index : *data->weight_indices()) {
    if (weight_index >= codebook_size) {
      return absl::InvalidArgumentError(
          absl::StrCat("Quantized weight index ", weight_index,
                       " out of range for codebook size ", codebook_size));
    }
  }
  return absl::OkStatus();
}

bool HasQuantizedWeights(const FeatureIndexerData& data) {
  return data.weights_type() ==
             FeatureWeightsData::FeatureWeightsQuantizedFixed8 ||
         data.weights_type() ==
             FeatureWeightsData::FeatureWeightsQuantizedFixed16;
}

template <typename T>
void ExportQuantizedWeightsData(const T* data,
                                FloatFeatureWeightVector* weight_vector) {
  const auto& indices = *data->weight_indices();
  const auto& codebook = *data->codebook();
  weight_vector->reserve(indices.size());
  for (const auto weight_index : indices)
    weight_vector->push_back(codebook[weight_index]);
}

void ExportWeightsData(const FeatureIndexerData& fi_data,
                       FloatFeatureWeightVector* weight_vector) {
  weight_vector->clear();
  switch (fi_data.weights_type()) {
    case FeatureWeightsData::FeatureWeightsFloats: {
      const auto* data = fi_data.weights_as_FeatureWeightsFloats();
      weight_vector->reserve(data->weights()->size());
      std::copy(data->weights()->begin(), data->weights()->end(),
                std::back_inserter(*weight_vector));
      break;
    }
    case FeatureWeightsData::FeatureWeightsQuantizedFixed8:
      ExportQuantizedWeightsData(
          fi_data.weights_as_FeatureWeightsQuantizedFixed8(), weight_vector);
      break;
    case FeatureWeightsData::FeatureWeightsQuantizedFixed16:
      ExportQuantizedWeightsData(
          fi_data.weights_as_FeatureWeightsQuantizedFixed16(), weight_vector);
      break;
    case FeatureWeightsData::NONE:
      break;
  }
}

template <typename T>
float GetQuantizedWeight(const T* qw, IndexedFloatFeature::IndexType index) {
  return qw->codebook()->Get(qw->weight_indices()->Get(index));
}

}  // namespace

float FeatureIndexer::GetWeight(IndexedFloatFeature::IndexType index) const {
  switch (feature_indexer_data_->weights_type()) {
    case FeatureWeightsData::FeatureWeightsFloats:
      return feature_indexer_data_->weights_as_FeatureWeightsFloats()
          ->weights()
          ->Get(index);
    case FeatureWeightsData::FeatureWeightsQuantizedFixed8:
      return GetQuantizedWeight(
          feature_indexer_data_->weights_as_FeatureWeightsQuantizedFixed8(),
          index);
    case FeatureWeightsData::FeatureWeightsQuantizedFixed16:
      return GetQuantizedWeight(
          feature_indexer_data_->weights_as_FeatureWeightsQuantizedFixed16(),
          index);
    case FeatureWeightsData::NONE:
      return 0;
  }
}

namespace {

float FloatDotProduct(const flatbuffers::Vector<float>* weights,
                      absl::Span<const IndexedFloatFeature> fv) {
  float result = 0.0;
  for (const auto [index, value] : fv) result += (*weights)[index] * value;
  return result;
}

template <typename T>
float QuantizedDotProduct(const T* qw,
                          absl::Span<const IndexedFloatFeature> fv) {
  const auto* codebook = qw->codebook();
  const auto* weight_indices = qw->weight_indices();
  float result = 0.0;
  for (const auto [index, value] : fv)
    result += (*codebook)[(*weight_indices)[index]] * value;
  return result;
}

}  // namespace

float FeatureIndexer::Dot(absl::Span<const IndexedFloatFeature> fv) const {
  switch (feature_indexer_data_->weights_type()) {
    case FeatureWeightsData::FeatureWeightsFloats:
      return FloatDotProduct(
          feature_indexer_data_->weights_as_FeatureWeightsFloats()->weights(),
          fv);
    case FeatureWeightsData::FeatureWeightsQuantizedFixed8:
      return QuantizedDotProduct(
          feature_indexer_data_->weights_as_FeatureWeightsQuantizedFixed8(),
          fv);
    case FeatureWeightsData::FeatureWeightsQuantizedFixed16:
      return QuantizedDotProduct(
          feature_indexer_data_->weights_as_FeatureWeightsQuantizedFixed16(),
          fv);
    case FeatureWeightsData::NONE:
      return 0;
  }
}

absl::Status FeatureIndexer::ExportWeights(
    FloatFeatureWeightVector* weight_vector) const {
  ExportWeightsData(*feature_indexer_data_, weight_vector);
  return absl::OkStatus();
}

// Returns true if the weights are quantized.
bool FeatureIndexer::IsQuantized() const {
  return HasQuantizedWeights(*feature_indexer_data_);
}

namespace {

template <typename T>
std::size_t QuantizedWeightsByteSize(const T* data) {
  return sizeof((*data->weight_indices())[0]) * data->weight_indices()->size() +
         sizeof((*data->codebook())[0]) * data->codebook()->size();
}

}  // namespace

absl::StatusOr<std::size_t> ValidateLookupCacheHeader(
    const FeatureLookupCache& lookup_cache) {
  const auto* entries = lookup_cache.entries();
  RET_CHECK_NE(entries, nullptr);
  const std::size_t num_entries = entries->size();
  RET_CHECK_NE(lookup_cache.hash_multiplier(), 0u);
  RET_CHECK_GT(num_entries, 0u);
  RET_CHECK_EQ(num_entries % 2, 0u);
  const std::size_t num_buckets = num_entries / 2;
  RET_CHECK(absl::has_single_bit(num_buckets));
  RET_CHECK_LE(num_buckets, kMaxLookupCacheBuckets);
  return num_buckets;
}

absl::Status FeatureIndexer::Load(
    const FeatureIndexerData* feature_indexer_data) {
  feature_indexer_data_ = feature_indexer_data;
  RET_CHECK_NE(feature_indexer_data, nullptr);

  if (!IsValidHashFunction(feature_indexer_data_->hash_fn())) {
    return absl::InvalidArgumentError(
        absl::StrCat("Unsupported FeatureIndexerHashFunction: ",
                     static_cast<int>(feature_indexer_data_->hash_fn())));
  }

  const auto* keys_data = feature_indexer_data_->keys();
  RET_CHECK_NE(keys_data, nullptr);
  const absl::Span<const char> keys_span(
      reinterpret_cast<const char*>(keys_data->data()), keys_data->size());
  ABSL_RETURN_IF_ERROR(
      ValidateEliasFanoHeaderAndMinSize(keys_span, "FeatureIndexerData.keys",
                                        elias_fano::Options::ZEROS)
          .status());
  ABSL_ASSIGN_OR_RETURN(elias_fano::Decoder decoder,
                        elias_fano::Decoder::Make(keys_span));

  const std::size_t num_keys = decoder.size();
  ABSL_RETURN_IF_ERROR(ValidateWeights(*feature_indexer_data_, num_keys));

  if (const auto* lookup_cache = feature_indexer_data_->lookup_cache();
      lookup_cache != nullptr) {
    ABSL_ASSIGN_OR_RETURN(const std::size_t num_buckets,
                          ValidateLookupCacheHeader(*lookup_cache));
    const std::size_t num_entries = num_buckets * 2;
    const auto* raw_entries = reinterpret_cast<const FeatureLookupCacheEntry*>(
        lookup_cache->entries()->Data());
    for (std::size_t i = 0; i < num_entries; ++i) {
      const std::uint32_t fp = raw_entries[i].fingerprint();
      const std::uint32_t id = raw_entries[i].id();
      if (fp == 0) {
        RET_CHECK_EQ(id, 0u);
      } else {
        RET_CHECK(id < num_keys || id == IndexedFloatFeature::kInvalidIndex);
      }
    }
  }

  decoder_.emplace(std::move(decoder));
  return absl::OkStatus();
}

absl::Status FeatureIndexer::Validate() const {
  ABSL_RETURN_IF_ERROR(status_);
  const auto* keys_data = feature_indexer_data_->keys();
  ABSL_RETURN_IF_ERROR(elias_fano::Validate(absl::MakeSpan(
      reinterpret_cast<const char*>(keys_data->data()), keys_data->size())));
  switch (feature_indexer_data_->weights_type()) {
    case FeatureWeightsData::FeatureWeightsFloats:
      return ValidateFiniteFloats(
          feature_indexer_data_->weights_as_FeatureWeightsFloats()->weights(),
          "FeatureWeightsFloats weights");
    case FeatureWeightsData::FeatureWeightsQuantizedFixed8: {
      const auto* data =
          feature_indexer_data_->weights_as_FeatureWeightsQuantizedFixed8();
      ABSL_RETURN_IF_ERROR(ValidateFiniteFloats(
          data->codebook(), "FeatureWeightsQuantizedFixed8 codebook"));
      return ValidateQuantizedWeightIndices(data, 1u << 8);
    }
    case FeatureWeightsData::FeatureWeightsQuantizedFixed16: {
      const auto* data =
          feature_indexer_data_->weights_as_FeatureWeightsQuantizedFixed16();
      ABSL_RETURN_IF_ERROR(ValidateFiniteFloats(
          data->codebook(), "FeatureWeightsQuantizedFixed16 codebook"));
      return ValidateQuantizedWeightIndices(data, 1u << 16);
    }
    case FeatureWeightsData::NONE:
      return absl::OkStatus();
  }
  return absl::InvalidArgumentError(
      absl::StrCat("Unsupported weights_data type: ",
                   static_cast<int>(feature_indexer_data_->weights_type())));
}

std::size_t FeatureIndexer::lookup_cache_size() const {
  if (!status_.ok() || feature_indexer_data_ == nullptr ||
      feature_indexer_data_->lookup_cache() == nullptr ||
      feature_indexer_data_->lookup_cache()->entries() == nullptr) {
    return 0;
  }
  return feature_indexer_data_->lookup_cache()->entries()->size();
}

std::string FeatureIndexer::SizeDebugString() const {
  if (!status_.ok()) {
    return absl::StrCat("FeatureIndexer (error: ", status_.ToString(), ")");
  }
  std::size_t total_value_bytes = 0;
  switch (feature_indexer_data_->weights_type()) {
    case FeatureWeightsData::FeatureWeightsFloats: {
      const auto* data =
          feature_indexer_data_->weights_as_FeatureWeightsFloats();
      total_value_bytes =
          sizeof(data->weights()->Get(0)) * data->weights()->size();
      break;
    }
    case FeatureWeightsData::FeatureWeightsQuantizedFixed8:
      total_value_bytes = QuantizedWeightsByteSize(
          feature_indexer_data_->weights_as_FeatureWeightsQuantizedFixed8());
      break;
    case FeatureWeightsData::FeatureWeightsQuantizedFixed16:
      total_value_bytes = QuantizedWeightsByteSize(
          feature_indexer_data_->weights_as_FeatureWeightsQuantizedFixed16());
      break;
    case FeatureWeightsData::NONE:
      total_value_bytes = 0;
      break;
  }

  const std::size_t num_keys = decoder_->size();
  const std::size_t total_key_bytes = feature_indexer_data_->keys()->size();
  const std::size_t cache_entries = lookup_cache_size();
  const std::size_t total_cache_bytes =
      cache_entries * sizeof(FeatureLookupCacheEntry);
  constexpr double kMByte = 1024.0 * 1024.0;
  std::string result = absl::StrCat(
      "FeatureIndexer #features=", strings::SimpleItoaWithCommas(num_keys),
      " key=", total_key_bytes / kMByte, "M ",
      "weights=", total_value_bytes / kMByte, "M ");
  if (cache_entries > 0) {
    absl::StrAppend(&result, "cache=", total_cache_bytes / kMByte, "M ");
  }
  absl::StrAppend(
      &result, "total=",
      (total_value_bytes + total_key_bytes + total_cache_bytes) / kMByte, "M.");
  if (HasQuantizedWeights(*feature_indexer_data_)) {
    absl::StrAppend(&result, " Quantized as ",
                    feature_indexer_data_->weights_type() ==
                            FeatureWeightsData::FeatureWeightsQuantizedFixed16
                        ? "fixed16"
                        : "fixed8");
  }
  return result;
}

std::size_t FeatureIndexer::GetNumWeights(const FeatureIndexerData& fi_data) {
  switch (fi_data.weights_type()) {
    case FeatureWeightsData::FeatureWeightsFloats: {
      const auto* data = fi_data.weights_as_FeatureWeightsFloats();
      return data != nullptr && data->weights() != nullptr
                 ? data->weights()->size()
                 : 0;
    }
    case FeatureWeightsData::FeatureWeightsQuantizedFixed8: {
      const auto* data = fi_data.weights_as_FeatureWeightsQuantizedFixed8();
      return data != nullptr && data->weight_indices() != nullptr
                 ? data->weight_indices()->size()
                 : 0;
    }
    case FeatureWeightsData::FeatureWeightsQuantizedFixed16: {
      const auto* data = fi_data.weights_as_FeatureWeightsQuantizedFixed16();
      return data != nullptr && data->weight_indices() != nullptr
                 ? data->weight_indices()->size()
                 : 0;
    }
    case FeatureWeightsData::NONE:
      return 0;
  }
  return 0;
}

namespace {

// Compact contiguous array of uncached `FeatureIndexerImpl` instances.
class FeatureIndexersArrayImpl final : public FeatureIndexersArray {
  using Element = FeatureIndexerImpl;

 public:
  FeatureIndexersArrayImpl(absl::Span<const FeatureIndexerData* const> datas,
                           absl::Status& status)
      // We allocate the memory first and then use placement new because
      // `FeatureIndexerImpl` does not have a default constructor.
      : mem_(new (std::align_val_t(alignof(Element)))
                 std::byte[datas.size() * sizeof(Element)]) {
    status = Init(datas);
  }

  ~FeatureIndexersArrayImpl() override {
    while (n_--)
      reinterpret_cast<Element*>(&mem_[n_ * sizeof(Element)])->~Element();
    operator delete[](mem_, std::align_val_t(alignof(Element)));
  }

  const FeatureIndexer& operator[](std::size_t i) const override {
    return *reinterpret_cast<Element*>(&mem_[i * sizeof(Element)]);
  }

 private:
  absl::Status Init(absl::Span<const FeatureIndexerData* const> datas) {
    const std::size_t mem_size = datas.size() * sizeof(Element);
    for (std::size_t i = 0; i < mem_size; i += sizeof(Element)) {
      ABSL_RETURN_IF_ERROR((new (&mem_[i]) Element(datas[n_++]))->status())
          << " when constructing a feature indexer with index " << (n_ - 1);
    }
    return absl::OkStatus();
  }

  std::size_t n_ = 0;
  std::byte* const mem_;
};

// Polymorphic array of `FeatureIndexer` instances used when at least one
// element carries a static lookup cache.
class VectorFeatureIndexersArrayImpl final : public FeatureIndexersArray {
 public:
  explicit VectorFeatureIndexersArrayImpl(
      std::vector<std::unique_ptr<FeatureIndexer>> indexers)
      : indexers_(std::move(indexers)) {}

  const FeatureIndexer& operator[](std::size_t i) const override {
    return *indexers_[i];
  }

 private:
  std::vector<std::unique_ptr<FeatureIndexer>> indexers_;
};

}  // namespace

absl::StatusOr<std::unique_ptr<FeatureIndexersArray>>
FeatureIndexersArray::Make(
    std::size_t n,
    absl::FunctionRef<const FeatureIndexerData*(std::size_t)> gen) {
  if (n == 0) return nullptr;
  std::vector<const FeatureIndexerData*> datas;
  datas.reserve(n);
  bool any_cached = false;
  for (std::size_t i = 0; i < n; ++i) {
    const FeatureIndexerData* data = gen(i);
    datas.push_back(data);
    if (data != nullptr && data->lookup_cache() != nullptr) {
      any_cached = true;
    }
  }
  if (!any_cached) {
    absl::Status status;
    auto result = std::make_unique<FeatureIndexersArrayImpl>(datas, status);
    ABSL_RETURN_IF_ERROR(status);
    return result;
  }
  std::vector<std::unique_ptr<FeatureIndexer>> indexers;
  indexers.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    auto fi = FeatureIndexer::New(datas[i]);
    ABSL_RETURN_IF_ERROR(fi->status())
        << " when constructing a feature indexer with index " << i;
    indexers.push_back(std::move(fi));
  }
  return std::make_unique<VectorFeatureIndexersArrayImpl>(std::move(indexers));
}

}  // namespace subako_nlp
