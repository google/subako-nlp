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

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/log/check.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/structured_perceptron/feature.h"
#include "subako_nlp/structured_perceptron/feature_indexer.lite.fbs.h"
#include "subako_nlp/structured_perceptron/feature_indexer_build.h"
#include "subako_nlp/structured_perceptron/mutable_feature_indexer.h"

#define EXPECT_NOT_OK(expression) \
  EXPECT_THAT(expression, ::testing::Not(::absl_testing::IsOk()))

namespace subako_nlp {
namespace {

void MakeTestFeatureIndexer(absl::btree_map<std::string, float>* expected,
                            const MutableFeatureIndexer& feature_indexer) {
  auto* w = feature_indexer.mutable_weight_vector();
  for (int i = 0; i < 500; ++i) {
    const std::string key = absl::StrCat("key", i % 500);
    const float v = static_cast<float>(i % 100);
    const int id = feature_indexer.id(key);
    CHECK_NE(-1, id);
    (*expected)[key] = v;
    (*w)[id] = v;
  }
}
}  // namespace

TEST(FeatureIndexerTest, BasicTest) {
  flatbuffers::FlatBufferBuilder fbb;
  const FeatureIndexerData* fi_data = nullptr;
  absl::btree_map<std::string, float> expected;

  {
    const MutableFeatureIndexer feature_indexer{
        FeatureIndexerHashFunction::XXHASH32};
    ABSL_EXPECT_OK(feature_indexer.status());
    EXPECT_EQ(0, feature_indexer.size());
    EXPECT_TRUE(feature_indexer.mutable_weight_vector()->empty());
    MakeTestFeatureIndexer(&expected, feature_indexer);
    EXPECT_EQ(500, feature_indexer.size());
    ABSL_ASSERT_OK_AND_ASSIGN(const auto data_offset,
                              feature_indexer.Save(&fbb));
    fbb.Finish(data_offset);
    fi_data = flatbuffers::GetRoot<FeatureIndexerData>(fbb.GetBufferPointer());
  }

  {
    // feature_indexer_proto must be passed for immutable mode.
    const auto fi = FeatureIndexer::New(nullptr);
    EXPECT_NOT_OK(fi->status());
  }

  // Immutable mode.
  {
    const auto immutable_feature_indexer = FeatureIndexer::New(fi_data);
    ABSL_EXPECT_OK(immutable_feature_indexer->status());
    // feature with zero weight are ignored.
    EXPECT_EQ(500 - 5, immutable_feature_indexer->size());
    for (const auto& [key, expected_weight] : expected) {
      const int id = immutable_feature_indexer->id(key);
      if (id == -1) {
        EXPECT_EQ(0.0, expected_weight);
      } else {
        EXPECT_EQ(immutable_feature_indexer->GetWeight(id), expected_weight);
      }
    }
  }

  // Mutable mode.
  {
    const MutableFeatureIndexer mutable_feature_indexer(fi_data);
    ABSL_ASSERT_OK(mutable_feature_indexer.status());
    EXPECT_EQ(500 - 5, mutable_feature_indexer.size());
    auto* w = mutable_feature_indexer.mutable_weight_vector();
    for (const auto& it : expected) {
      const int id = mutable_feature_indexer.id(it.first);
      EXPECT_NE(-1, id);
      EXPECT_EQ((*w)[id], it.second);
    }
    EXPECT_EQ(500, mutable_feature_indexer.size());
  }
}

TEST(FeatureIndexerTest, Invalid_NumKeysNeqNumWeights) {
  flatbuffers::FlatBufferBuilder fbb;
  const auto fb_keys = BuildFeatureKeysData(
      std::vector<IndexedFloatFeature::IndexType>{{1, 2}}, &fbb);
  const auto fb_weights =
      CreateFeatureWeightsFloats(fbb, fbb.CreateVector(std::vector<float>{1.0}))
          .Union();
  const auto data_offset = CreateFeatureIndexerData(
      fbb, fb_keys, FeatureWeightsData::FeatureWeightsFloats, fb_weights,
      FeatureIndexerHashFunction::XXHASH32);
  const auto feature_indexer = FeatureIndexer::New(
      flatbuffers::GetTemporaryPointer<FeatureIndexerData>(fbb, data_offset));
  EXPECT_NOT_OK(feature_indexer->status());
}

TEST(FeatureIndexersArrayTest, Basic) {
  flatbuffers::FlatBufferBuilder fbb;
  const auto fb_keys1 = BuildFeatureKeysData(
      std::vector<IndexedFloatFeature::IndexType>{{1, 2}}, &fbb);
  const auto fb_weights1 =
      CreateFeatureWeightsFloats(fbb,
                                 fbb.CreateVector(std::vector<float>{1.0, 2.0}))
          .Union();

  const auto fb_keys2 = BuildFeatureKeysData(
      std::vector<IndexedFloatFeature::IndexType>{{3, 4}}, &fbb);
  const auto fb_weights2 =
      CreateFeatureWeightsFloats(fbb,
                                 fbb.CreateVector(std::vector<float>{3.0, 4.0}))
          .Union();

  const FeatureIndexerData* const data[2]{
      flatbuffers::GetTemporaryPointer<FeatureIndexerData>(
          fbb, CreateFeatureIndexerData(
                   fbb, fb_keys1, FeatureWeightsData::FeatureWeightsFloats,
                   fb_weights1, FeatureIndexerHashFunction::XXHASH32)),
      flatbuffers::GetTemporaryPointer<FeatureIndexerData>(
          fbb, CreateFeatureIndexerData(
                   fbb, fb_keys2, FeatureWeightsData::FeatureWeightsFloats,
                   fb_weights2, FeatureIndexerHashFunction::XXHASH32))};

  ABSL_ASSERT_OK_AND_ASSIGN(
      const auto indexers_ptr,
      FeatureIndexersArray::Make(2, [&](std::size_t i) { return data[i]; }));
  const auto& indexers = *indexers_ptr;
  EXPECT_EQ(indexers[0].GetWeight(0), 1.0);
  EXPECT_EQ(indexers[0].GetWeight(1), 2.0);
  EXPECT_EQ(indexers[1].GetWeight(0), 3.0);
  EXPECT_EQ(indexers[1].GetWeight(1), 4.0);
}

bool MixAndCheck(Fingerprint32Mixer& mixer,
                 absl::btree_set<std::uint32_t>& fingerprints,
                 std::uint32_t constituent_fingerprint) {
  mixer.Add(constituent_fingerprint);
  std::uint32_t value = mixer.Value();
  // Multiple calls to Value() without adding fingerprints is idempotent and no
  // fingerprint is repeated.
  const bool result =
      value == mixer.Value() && fingerprints.find(value) == fingerprints.end();
  fingerprints.insert(value);
  return result;
}

class Fingerprint32MixerTest
    : public ::testing::TestWithParam<FeatureIndexerHashFunction> {};

TEST_P(Fingerprint32MixerTest, Basic) {
  // We collect all fingerprints produced by the mixer and check that different
  // sequences of constituent fingerprints yield different overall fingerprints.
  Fingerprint32Mixer mixer{GetParam()};
  absl::btree_set<std::uint32_t> fingerprints;

  // Fingerprint of the empty sequence.
  fingerprints.insert(mixer.Value());

  // [0, 127] added 3 times (having the same value multiple times should produce
  // different fingerprints).
  for (std::uint32_t i = 0; i < 128; ++i) {
    EXPECT_TRUE(MixAndCheck(mixer, fingerprints, i));
  }
  for (std::uint32_t i = 0; i < 128; ++i) {
    EXPECT_TRUE(MixAndCheck(mixer, fingerprints, i));
  }
  for (std::uint32_t i = 0; i < 128; ++i) {
    EXPECT_TRUE(MixAndCheck(mixer, fingerprints, i));
  }

  // A single bit set.
  for (std::uint32_t i = 0; i < 31; ++i) {
    EXPECT_TRUE(MixAndCheck(mixer, fingerprints, 1 << i));
  }
  // A block of bits set.
  for (std::uint32_t i = 0; i < 31; ++i) {
    EXPECT_TRUE(MixAndCheck(mixer, fingerprints, (1 << i) - 1));
  }

  // All fingerprints produced so far.
  absl::btree_set<std::uint32_t> fingerprints_so_far = fingerprints;
  for (auto fingerprint : fingerprints_so_far) {
    EXPECT_TRUE(MixAndCheck(mixer, fingerprints, fingerprint));
  }
}

INSTANTIATE_TEST_SUITE_P(
    HashFunction, Fingerprint32MixerTest,
    testing::Values(FeatureIndexerHashFunction::FARMHASH32,
                    FeatureIndexerHashFunction::XXHASH32,
                    FeatureIndexerHashFunction::XXHASH3_32));

}  // namespace subako_nlp
