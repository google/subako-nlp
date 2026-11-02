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
#include <iterator>
#include <memory>
#include <new>
#include <string>

#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "flatbuffers/vector.h"
#include "gloop/strings/numbers.h"
#include "gloop/util/coding/elias_fano/coding.h"
#include "gloop/util/status/ret_check.h"
#include "subako_nlp/structured_perceptron/feature.h"
#include "subako_nlp/structured_perceptron/feature_indexer.lite.fbs.h"

namespace subako_nlp {

namespace {

class FeatureIndexerImpl final : public FeatureIndexer {
 public:
  explicit FeatureIndexerImpl(const FeatureIndexerData* feature_indexer_data)
      : FeatureIndexer(feature_indexer_data) {}

  // Returns IndexedFloatFeature::kInvalidIndex if the key is unknown.
  IndexedFloatFeature::IndexType idFromFingerprint(
      IndexedFloatFeature::IndexType fp) const override {
    const auto idx = decoder_->LowerBound(fp);
    if (idx < decoder_->size() && *decoder_->IteratorAt(idx) == fp) return idx;
    return IndexedFloatFeature::kInvalidIndex;
  }
};

}  // namespace

// static
std::unique_ptr<FeatureIndexer> FeatureIndexer::New(
    const FeatureIndexerData* feature_indexer_data) {
  return std::make_unique<FeatureIndexerImpl>(feature_indexer_data);
}

namespace {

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

absl::Status FeatureIndexer::Load(
    const FeatureIndexerData* feature_indexer_data) {
  feature_indexer_data_ = feature_indexer_data;
  RET_CHECK_NE(feature_indexer_data, nullptr);

  const auto* keys_data = feature_indexer_data_->keys();
  RET_CHECK_NE(keys_data, nullptr);
  ABSL_ASSIGN_OR_RETURN(
      decoder_,
      elias_fano::Decoder::Make(absl::MakeSpan(
          reinterpret_cast<const char*>(feature_indexer_data_->keys()->data()),
          feature_indexer_data_->keys()->size())));

  const std::size_t num_keys = decoder_->size();
  switch (feature_indexer_data_->weights_type()) {
    case FeatureWeightsData::FeatureWeightsFloats: {
      const auto* data =
          feature_indexer_data_->weights_as_FeatureWeightsFloats();
      RET_CHECK_EQ(data->weights()->size(), num_keys);
      break;
    }
    case FeatureWeightsData::FeatureWeightsQuantizedFixed8: {
      const auto* data =
          feature_indexer_data_->weights_as_FeatureWeightsQuantizedFixed8();
      RET_CHECK_EQ(data->weight_indices()->size(), num_keys);
      RET_CHECK_EQ(data->codebook()->size(), 1 << 8);
      break;
    }
    case FeatureWeightsData::FeatureWeightsQuantizedFixed16: {
      const auto* data =
          feature_indexer_data_->weights_as_FeatureWeightsQuantizedFixed16();
      RET_CHECK_EQ(data->weight_indices()->size(), num_keys);
      RET_CHECK_EQ(data->codebook()->size(), 1 << 16);
      break;
    }
    case FeatureWeightsData::NONE:
      return absl::InvalidArgumentError("weights_data type is NONE");
  }

  return absl::OkStatus();
}

std::string FeatureIndexer::SizeDebugString() const {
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
  constexpr double kMByte = 1024.0 * 1024.0;
  std::string result = absl::StrCat(
      "FeatureIndexer #features=", strings::SimpleItoaWithCommas(num_keys),
      " key=", total_key_bytes / kMByte, "M ",
      "weights=", total_value_bytes / kMByte, "M ",
      "total=", (total_value_bytes + total_key_bytes) / kMByte, "M.");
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
      return data->weights()->size();
    }
    case FeatureWeightsData::FeatureWeightsQuantizedFixed8: {
      const auto* data = fi_data.weights_as_FeatureWeightsQuantizedFixed8();
      return data->weight_indices()->size();
    }
    case FeatureWeightsData::FeatureWeightsQuantizedFixed16: {
      const auto* data = fi_data.weights_as_FeatureWeightsQuantizedFixed16();
      return data->weight_indices()->size();
    }
    case FeatureWeightsData::NONE:
      return 0;
  }
}

namespace {

class FeatureIndexersArrayImpl final : public FeatureIndexersArray {
  using Element = FeatureIndexerImpl;

 public:
  FeatureIndexersArrayImpl(
      std::size_t n,
      absl::FunctionRef<const FeatureIndexerData*(std::size_t)> gen,
      absl::Status* status)
      // We allocate the memory first and then use placement new because
      // `FeatureIndexerImpl` does not have a default constructor.
      : mem_(new (std::align_val_t(alignof(Element)))
                 std::byte[n * sizeof(Element)]) {
    *status = Init(n, gen);
  }

  ~FeatureIndexersArrayImpl() {
    while (n_--)
      reinterpret_cast<Element*>(&mem_[n_ * sizeof(Element)])->~Element();
    operator delete[](mem_, std::align_val_t(alignof(Element)));
  }

  const FeatureIndexer& operator[](std::size_t i) const {
    return *reinterpret_cast<Element*>(&mem_[i * sizeof(Element)]);
  }

 private:
  absl::Status Init(
      std::size_t n,
      absl::FunctionRef<const FeatureIndexerData*(std::size_t)> gen) {
    const std::size_t mem_size = n * sizeof(Element);
    for (std::size_t i = 0; i < mem_size; i += sizeof(Element)) {
      ABSL_RETURN_IF_ERROR((new (&mem_[i]) Element(gen(n_++)))->status())
          << " when constructing a feature indexer with index " << (n_ - 1);
    }
    return absl::OkStatus();
  }

  std::size_t n_ = 0;
  std::byte* const mem_;
};

}  // namespace

absl::StatusOr<std::unique_ptr<FeatureIndexersArray>>
FeatureIndexersArray::Make(
    std::size_t n,
    absl::FunctionRef<const FeatureIndexerData*(std::size_t)> gen) {
  if (n == 0) return nullptr;
  absl::Status status;
  auto result = std::make_unique<FeatureIndexersArrayImpl>(n, gen, &status);
  ABSL_RETURN_IF_ERROR(status);
  return result;
}

}  // namespace subako_nlp
