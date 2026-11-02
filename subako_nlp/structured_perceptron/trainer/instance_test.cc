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

#include "subako_nlp/structured_perceptron/trainer/instance.h"

#include "absl/container/flat_hash_map.h"
#include "absl/status/status_matchers.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/structured_perceptron/feature.h"

namespace subako_nlp {
namespace {

using ::testing::Eq;
using ::testing::Field;
using ::testing::FloatEq;
using ::testing::UnorderedElementsAre;

TEST(FeatureVectorDiffsToSparseGradient, BasicTest) {
  const IndexedFloatFeatureVector a = {{{1, 0.1}, {2, 0.2}, {3, -0.3}}};
  const IndexedFloatFeatureVector b = {{{1, 0.1}, {4, -0.4}}};
  const IndexedFloatFeatureVector c = {{{2, 0.2}}};
  const absl::flat_hash_map<const IndexedFloatFeatureVector*, int> diff = {
      {&a, 1}, {&b, -1}, {&c, 1}};

  IndexedFloatFeatureVector result;
  FeatureVectorDiffsToSparseGradient(diff, &result);

  const auto FeatureEq = [](int index, float approx_value) {
    return AllOf(Field(&IndexedFloatFeature::index, Eq(index)),
                 Field(&IndexedFloatFeature::value, FloatEq(approx_value)));
  };
  EXPECT_THAT(result,
              UnorderedElementsAre(FeatureEq(2, 0.4), FeatureEq(3, -0.3),
                                   FeatureEq(4, 0.4)));
}

}  // namespace
}  // namespace subako_nlp
