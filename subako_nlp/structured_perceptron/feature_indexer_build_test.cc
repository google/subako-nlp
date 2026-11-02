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

#include "subako_nlp/structured_perceptron/feature_indexer_build.h"

#include <cstdint>
#include <string>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/status/status_matchers.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "gloop/util/gtl/iterator_range.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/structured_perceptron/feature.h"
#include "subako_nlp/structured_perceptron/feature_indexer.h"
#include "subako_nlp/structured_perceptron/feature_indexer.lite.fbs.h"

namespace subako_nlp {
namespace {

using ::testing::ElementsAreArray;
using ::testing::UnorderedElementsAreArray;

TEST(BuildFeatureIndexerDataTest, DebugFeatures) {
  flatbuffers::FlatBufferBuilder fbb;
  const absl::flat_hash_map<std::uint32_t, IndexedFloatFeature::IndexType> dic{
      {{0, 0}, {100, 1}, {200, 2}, {300, 3}, {400, 4}}};
  const FloatFeatureWeightVector weights{{0.0, 0.1, 0.0, 0.3, 0.4}};
  std::vector<absl::InlinedVector<std::string, 1>> debug_features{
      {"0"}, {"1"}, {"2"}, {"3"}, {"4"}};
  const std::vector<absl::InlinedVector<std::string, 1>>
      expected_debug_features{{"1"}, {"3"}, {"4"}};

  ABSL_ASSERT_OK_AND_ASSIGN(
      const auto fi_data_offset,
      BuildFeatureIndexerData(dic, weights,
                              FeatureIndexerHashFunction::XXHASH32, &fbb,
                              &debug_features));
  EXPECT_THAT(debug_features,
              UnorderedElementsAreArray(expected_debug_features));
  auto fi = FeatureIndexer::New(
      flatbuffers::GetTemporaryPointer(fbb, fi_data_offset));
  ABSL_ASSERT_OK(fi->status());
}

TEST(CopyFeatureIndexerDataTest, FloatWeights) {
  const std::vector<IndexedFloatFeature::IndexType> keys{1, 2, 3};
  const std::vector<float> weights{0.1f, 0.2f, 0.3f};
  flatbuffers::FlatBufferBuilder fbb_a;
  const auto& a = *flatbuffers::GetTemporaryPointer(
      fbb_a, CreateFeatureIndexerData(
                 fbb_a, BuildFeatureKeysData(keys, &fbb_a),
                 FeatureWeightsData::FeatureWeightsFloats,
                 CreateFeatureWeightsFloats(fbb_a, fbb_a.CreateVector(weights))
                     .Union(),
                 FeatureIndexerHashFunction::XXHASH32));

  flatbuffers::FlatBufferBuilder fbb_b;
  const auto& b = *flatbuffers::GetTemporaryPointer(
      fbb_b, CopyFeatureIndexerData(a, &fbb_b));

  ASSERT_EQ(b.weights_type(), a.weights_type());
  const auto& b_weights = *b.weights_as_FeatureWeightsFloats()->weights();

  EXPECT_THAT(gtl::make_range(std::cbegin(b_weights), std::cend(b_weights)),
              ElementsAreArray(weights));
}

}  // namespace
}  // namespace subako_nlp
