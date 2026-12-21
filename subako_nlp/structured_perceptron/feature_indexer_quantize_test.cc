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

#include "subako_nlp/structured_perceptron/feature_indexer_quantize.h"

#include <cstddef>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/structured_perceptron/feature.h"
#include "subako_nlp/structured_perceptron/feature_indexer.h"
#include "subako_nlp/structured_perceptron/feature_indexer.lite.fbs.h"
#include "subako_nlp/structured_perceptron/feature_indexer_build.h"
#include "subako_nlp/structured_perceptron/mutable_feature_indexer.h"
#include "subako_nlp/structured_perceptron/trainer/quantize_weights.h"

namespace subako_nlp {
namespace {

using ::testing::ElementsAreArray;
using ::testing::WhenSorted;

TEST(FeatureIndexerQuantizeTest, BasicTest) {
  std::vector<float> weights;
  std::mt19937 gen(0);
  std::normal_distribution<> nd{0.0, 1.0};

  for (int i = 0; i < 70000; ++i) weights.push_back(nd(gen));

  flatbuffers::FlatBufferBuilder fbb_non_quantized;
  const FeatureIndexerData* fi_data = nullptr;

  flatbuffers::FlatBufferBuilder fbb_q8;
  const FeatureIndexerData* fi_data_q8 = nullptr;

  flatbuffers::FlatBufferBuilder fbb_q16;
  const FeatureIndexerData* fi_data_q16 = nullptr;
  {
    // Build the non-quantized feature indexer data.
    {
      MutableFeatureIndexer mut_feature_indexer{
          FeatureIndexerHashFunction::XXHASH32};
      FloatFeatureWeightVector* wv =
          mut_feature_indexer.mutable_weight_vector();
      for (int i = 0; i < weights.size(); ++i) {
        const int id = mut_feature_indexer.id(absl::StrCat("key", i));
        (*wv)[id] = weights[i];
      }
      ABSL_ASSERT_OK_AND_ASSIGN(const auto fi_data_offset,
                                mut_feature_indexer.Save(fbb_non_quantized));
      fi_data =
          flatbuffers::GetTemporaryPointer(fbb_non_quantized, fi_data_offset);
    }

    auto feature_indexer = FeatureIndexer::New(fi_data);
    ABSL_ASSERT_OK(feature_indexer->status());
    ASSERT_EQ(feature_indexer->size(), weights.size());

    // The weights are now sorted by key.
    // Verify that they're still the same and update the weights array.
    const auto* fi_data_weights =
        fi_data->weights_as_FeatureWeightsFloats()->weights();
    {
      std::vector<float> weights_sorted_by_key(fi_data_weights->begin(),
                                               fi_data_weights->end());
      ASSERT_EQ(weights_sorted_by_key.size(), weights.size());

      // Check that `weights` and `weights_sorted_by_key` contain the same
      // values (in any order, so we sort `weights` first).
      absl::c_sort(weights);
      EXPECT_THAT(weights_sorted_by_key, WhenSorted(ElementsAreArray(weights)));

      // Finally, update the `weights` array with the new weights order.
      weights = std::move(weights_sorted_by_key);
    }

    {
      ABSL_ASSERT_OK_AND_ASSIGN(
          const auto offset,
          QuantizeFeatureIndexerData(
              fi_data, quantization::QuantizationType::FIXED8, fbb_q8));
      fi_data_q8 = flatbuffers::GetTemporaryPointer(fbb_q8, offset);
    }
    {
      ABSL_ASSERT_OK_AND_ASSIGN(
          const auto offset,
          QuantizeFeatureIndexerData(
              fi_data, quantization::QuantizationType::FIXED16, fbb_q16));
      fi_data_q16 = flatbuffers::GetTemporaryPointer(fbb_q16, offset);
    }
  }

  {
    ASSERT_EQ(fi_data_q16->weights_type(),
              FeatureWeightsData::FeatureWeightsQuantizedFixed16);
    const auto feature_indexer = FeatureIndexer::New(fi_data_q16);
    FloatFeatureWeightVector wv;
    ABSL_EXPECT_OK(feature_indexer->ExportWeights(&wv));
    for (int i = 0; i < weights.size(); ++i) {
      const int id = feature_indexer->id(absl::StrCat("key", i));
      EXPECT_NEAR(weights[id], wv[id], 0.05);
      EXPECT_NEAR(weights[id], feature_indexer->Score(id, 1.0), 0.05);
    }

    IndexedFloatFeatureVector fv = {{{feature_indexer->id("key0"), 1.0f},
                                     {feature_indexer->id("key2"), -1.0f},
                                     {feature_indexer->id("key6"), 2.0f}}};
    EXPECT_NEAR(feature_indexer->Dot(fv),
                fv[0].value * wv[fv[0].index] + fv[1].value * wv[fv[1].index] +
                    fv[2].value * wv[fv[2].index],
                0.01);
  }

  {
    ASSERT_EQ(fi_data_q8->weights_type(),
              FeatureWeightsData::FeatureWeightsQuantizedFixed8);
    const auto feature_indexer = FeatureIndexer::New(fi_data_q8);
    FloatFeatureWeightVector wv;
    ABSL_EXPECT_OK(feature_indexer->ExportWeights(&wv));
    for (int i = 0; i < weights.size(); ++i) {
      const int id = feature_indexer->id(absl::StrCat("key", i));
      EXPECT_NEAR(weights[id], wv[id], 0.2);
      EXPECT_NEAR(weights[id], feature_indexer->Score(id, 1.0), 0.2);
    }

    IndexedFloatFeatureVector fv = {{{feature_indexer->id("key0"), 1.0f},
                                     {feature_indexer->id("key3"), -1.0f},
                                     {feature_indexer->id("key8"), 2.0f}}};
    EXPECT_NEAR(feature_indexer->Dot(fv),
                fv[0].value * wv[fv[0].index] + fv[1].value * wv[fv[1].index] +
                    fv[2].value * wv[fv[2].index],
                0.1);
  }
}

TEST(FeatureIndexerQuantizeTest, PreservesLookupCache) {
  // FIXED16 quantization requires at least 2^16 distinct weights.
  constexpr std::uint32_t kNumKeys = 70000;
  std::vector<std::uint32_t> keys;
  keys.reserve(kNumKeys);
  FloatFeatureWeightVector weights;
  weights.reserve(kNumKeys);
  absl::flat_hash_map<std::uint32_t, IndexedFloatFeature::IndexType> dic;
  dic.reserve(kNumKeys + 1);
  std::vector<std::uint32_t> counts;
  counts.reserve(kNumKeys + 1);
  for (std::uint32_t i = 1; i <= kNumKeys; ++i) {
    const std::uint32_t fp = i * 17;
    keys.push_back(fp);
    weights.push_back(static_cast<float>(i) * 0.001f - 35.0f);
    dic.emplace(fp, static_cast<IndexedFloatFeature::IndexType>(counts.size()));
    counts.push_back(i <= 200 ? 201 - i : 0);
  }
  // Absent hot key.
  dic.emplace(9999999u,
              static_cast<IndexedFloatFeature::IndexType>(counts.size()));
  counts.push_back(500);

  flatbuffers::FlatBufferBuilder cached_fbb;
  FeatureLookupCacheOptions options;
  options.max_entries = 64;
  options.hash_multiplier = 0x13579BDFu;
  ABSL_ASSERT_OK_AND_ASSIGN(
      const auto fb_cache,
      BuildFeatureLookupCache(dic, counts, keys, options, cached_fbb));
  ABSL_ASSERT_OK_AND_ASSIGN(
      const auto cached_offset,
      BuildFeatureIndexerDataFromVectors(keys, weights,
                                         FeatureIndexerHashFunction::XXHASH32,
                                         cached_fbb, fb_cache));
  cached_fbb.Finish(cached_offset);
  const auto* cached_data =
      flatbuffers::GetRoot<FeatureIndexerData>(cached_fbb.GetBufferPointer());
  ASSERT_NE(cached_data->lookup_cache(), nullptr);

  for (const auto qtype : {quantization::QuantizationType::FIXED8,
                           quantization::QuantizationType::FIXED16}) {
    flatbuffers::FlatBufferBuilder q_fbb;
    ABSL_ASSERT_OK_AND_ASSIGN(
        const auto q_offset,
        QuantizeFeatureIndexerData(cached_data, qtype, q_fbb));
    q_fbb.Finish(q_offset);
    const auto* q_data =
        flatbuffers::GetRoot<FeatureIndexerData>(q_fbb.GetBufferPointer());

    EXPECT_EQ(q_data->weights_type(),
              qtype == quantization::QuantizationType::FIXED8
                  ? FeatureWeightsData::FeatureWeightsQuantizedFixed8
                  : FeatureWeightsData::FeatureWeightsQuantizedFixed16);
    ASSERT_NE(q_data->lookup_cache(), nullptr);
    EXPECT_EQ(q_data->lookup_cache()->hash_multiplier(), 0x13579BDFu);
    ASSERT_EQ(q_data->lookup_cache()->entries()->size(), 64u);
    EXPECT_GE(q_fbb.GetBufferMinAlignment(), 16u);
    EXPECT_EQ(
        (q_data->lookup_cache()->entries()->Data() - q_fbb.GetBufferPointer()) %
            16,
        0);
    for (std::size_t i = 0; i < 64u; ++i) {
      EXPECT_EQ(q_data->lookup_cache()->entries()->Get(i)->fingerprint(),
                cached_data->lookup_cache()->entries()->Get(i)->fingerprint());
      EXPECT_EQ(q_data->lookup_cache()->entries()->Get(i)->id(),
                cached_data->lookup_cache()->entries()->Get(i)->id());
    }

    const auto fi = FeatureIndexer::New(q_data);
    ABSL_ASSERT_OK(fi->status());
    EXPECT_TRUE(fi->IsQuantized());
    EXPECT_EQ(fi->lookup_cache_size(), 64u);
    const float max_err =
        qtype == quantization::QuantizationType::FIXED8 ? 0.5f : 0.01f;
    for (std::size_t i = 0; i < 300; ++i) {
      EXPECT_EQ(fi->idFromFingerprint(keys[i]), i);
      EXPECT_NEAR(fi->GetWeight(i), weights[i], max_err);
    }
    EXPECT_EQ(fi->idFromFingerprint(keys.back()), kNumKeys - 1);
    EXPECT_NEAR(fi->GetWeight(kNumKeys - 1), weights.back(), max_err);
    EXPECT_EQ(fi->idFromFingerprint(9999999u),
              IndexedFloatFeature::kInvalidIndex);
  }
}

// TODO: Remove once FlatBufferBuilder* overloads are removed.
TEST(FeatureIndexerQuantizeTest, PointerOverloadsForwardAndRejectNull) {
  constexpr int kNumFeatures = 256;
  MutableFeatureIndexer mfi{FeatureIndexerHashFunction::XXHASH32};
  for (int i = 0; i < kNumFeatures; ++i) {
    (*mfi.mutable_weight_vector())[mfi.id(absl::StrCat("k", i))] =
        static_cast<float>(i + 1);
  }
  flatbuffers::FlatBufferBuilder* const null_fbb = nullptr;

  EXPECT_THAT(mfi.Save(null_fbb), ::testing::Not(::absl_testing::IsOk()));
  flatbuffers::FlatBufferBuilder fbb;
  ABSL_ASSERT_OK_AND_ASSIGN(const auto offset, mfi.Save(&fbb));
  fbb.Finish(offset);
  const auto* fi_data =
      flatbuffers::GetRoot<FeatureIndexerData>(fbb.GetBufferPointer());

  const std::vector<std::uint32_t> keys{10, 20};
  const std::vector<std::uint32_t> qweights{0, 1};
  std::vector<float> codebook(kNumFeatures, 0.0f);
  codebook[0] = 1.0f;
  codebook[1] = 2.0f;
  EXPECT_THAT(QuantizeFeatureIndexerData(
                  fi_data, quantization::QuantizationType::FIXED8, null_fbb),
              ::testing::Not(::absl_testing::IsOk()));
  EXPECT_THAT(BuildQuantizedFeatureIndexerData(
                  keys, quantization::QuantizationType::FIXED8, qweights,
                  codebook, FeatureIndexerHashFunction::XXHASH32, null_fbb),
              ::testing::Not(::absl_testing::IsOk()));
  EXPECT_THAT(
      BuildQuantizedFeatureWeightsData(quantization::QuantizationType::FIXED8,
                                       qweights, codebook, null_fbb),
      ::testing::Not(::absl_testing::IsOk()));

  flatbuffers::FlatBufferBuilder q_fbb;
  ABSL_ASSERT_OK_AND_ASSIGN(
      const auto q_offset,
      BuildQuantizedFeatureIndexerData(
          keys, quantization::QuantizationType::FIXED8, qweights, codebook,
          FeatureIndexerHashFunction::XXHASH32, &q_fbb));
  q_fbb.Finish(q_offset);
  const auto q_fi = FeatureIndexer::New(
      flatbuffers::GetRoot<FeatureIndexerData>(q_fbb.GetBufferPointer()));
  ABSL_ASSERT_OK(q_fi->status());
  EXPECT_EQ(q_fi->size(), 2u);

  flatbuffers::FlatBufferBuilder quant_fbb;
  ABSL_ASSERT_OK_AND_ASSIGN(
      const auto quant_offset,
      QuantizeFeatureIndexerData(
          fi_data, quantization::QuantizationType::FIXED8, &quant_fbb));
  quant_fbb.Finish(quant_offset);
  const auto quant_fi = FeatureIndexer::New(
      flatbuffers::GetRoot<FeatureIndexerData>(quant_fbb.GetBufferPointer()));
  ABSL_ASSERT_OK(quant_fi->status());
  EXPECT_EQ(quant_fi->size(), kNumFeatures);

  flatbuffers::FlatBufferBuilder weights_fbb;
  ABSL_ASSERT_OK(
      BuildQuantizedFeatureWeightsData(quantization::QuantizationType::FIXED8,
                                       qweights, codebook, &weights_fbb));
}

}  // namespace
}  // namespace subako_nlp
