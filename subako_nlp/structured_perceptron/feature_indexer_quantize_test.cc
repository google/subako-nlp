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

#include <random>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/structured_perceptron/feature.h"
#include "subako_nlp/structured_perceptron/feature_indexer.h"
#include "subako_nlp/structured_perceptron/feature_indexer.lite.fbs.h"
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
                                mut_feature_indexer.Save(&fbb_non_quantized));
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
              fi_data, quantization::QuantizationType::FIXED8, &fbb_q8));
      fi_data_q8 = flatbuffers::GetTemporaryPointer(fbb_q8, offset);
    }
    {
      ABSL_ASSERT_OK_AND_ASSIGN(
          const auto offset,
          QuantizeFeatureIndexerData(
              fi_data, quantization::QuantizationType::FIXED16, &fbb_q16));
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

}  // namespace
}  // namespace subako_nlp
