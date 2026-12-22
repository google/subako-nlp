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

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "flatbuffers/vector.h"
#include "gloop/util/gtl/iterator_range.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/structured_perceptron/feature.h"
#include "subako_nlp/structured_perceptron/feature_indexer.h"
#include "subako_nlp/structured_perceptron/feature_indexer.lite.fbs.h"
#include "subako_nlp/structured_perceptron/mutable_feature_weights.h"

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
                              FeatureIndexerHashFunction::XXHASH32, fbb,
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
  const auto fb_keys = BuildFeatureKeysData(keys, fbb_a);
  const auto fb_weights =
      CreateFeatureWeightsFloats(fbb_a, fbb_a.CreateVector(weights)).Union();
  const auto& a = *flatbuffers::GetTemporaryPointer(
      fbb_a, CreateFeatureIndexerData(
                 fbb_a, fb_keys, FeatureWeightsData::FeatureWeightsFloats,
                 fb_weights, FeatureIndexerHashFunction::XXHASH32));

  flatbuffers::FlatBufferBuilder fbb_b;
  const auto& b = *flatbuffers::GetTemporaryPointer(
      fbb_b, CopyFeatureIndexerData(a, fbb_b));

  ASSERT_EQ(b.weights_type(), a.weights_type());
  const auto& b_weights = *b.weights_as_FeatureWeightsFloats()->weights();

  EXPECT_THAT(gtl::make_range(std::cbegin(b_weights), std::cend(b_weights)),
              ElementsAreArray(weights));
  EXPECT_EQ(b.lookup_cache(), nullptr);
}

TEST(BuildFeatureLookupCacheTest, PriorityTieBreakingSlot0AndAbsentEntries) {
  const std::vector<std::uint32_t> sorted_keys{10, 20, 30, 40};
  const FloatFeatureWeightVector weights{{1.0f, 2.0f, 3.0f, 4.0f}};

  // Use num_buckets == 1 (2 slots) so all candidates compete in the same
  // bucket. Tie between fp=20 and fp=99 (both count=50) must pick fp=20;
  // hottest key fp=999 (absent, count=100) must land in slot 0.
  const absl::flat_hash_map<std::uint32_t, IndexedFloatFeature::IndexType> dic{
      {0u, 0},    // Skipped (fp == 0).
      {10u, 1},   // Skipped (count == 0).
      {999u, 2},  // Absent, hottest -> slot 0.
      {99u, 3},   // Absent, tied for #2 (loses tie to 20).
      {20u, 4},   // Present, tied for #2 (wins tie: 20 < 99) -> slot 1.
      {30u, 5},   // Lower count -> evicted.
  };
  const std::vector<std::uint32_t> counts{9999, 0, 100, 50, 50, 40};

  flatbuffers::FlatBufferBuilder fbb;
  FeatureLookupCacheOptions options;
  options.max_entries = 3;  // floor_pow2(3 / 2) = 1 bucket -> 2 entries.
  ABSL_ASSERT_OK_AND_ASSIGN(
      const auto fb_cache,
      BuildFeatureLookupCache(dic, counts, sorted_keys, options, fbb));
  ABSL_ASSERT_OK_AND_ASSIGN(
      const auto cached_offset,
      BuildFeatureIndexerDataFromVectors(sorted_keys, weights,
                                         FeatureIndexerHashFunction::XXHASH32,
                                         fbb, fb_cache));
  fbb.Finish(cached_offset);
  const auto* cached_data =
      flatbuffers::GetRoot<FeatureIndexerData>(fbb.GetBufferPointer());
  ASSERT_NE(cached_data->lookup_cache(), nullptr);
  const auto* entries = cached_data->lookup_cache()->entries();
  ASSERT_NE(entries, nullptr);
  ASSERT_EQ(entries->size(), 2u);
  EXPECT_GE(fbb.GetBufferMinAlignment(), 16u);
  EXPECT_EQ((entries->Data() - fbb.GetBufferPointer()) % 16, 0);

  EXPECT_EQ(entries->Get(0)->fingerprint(), 999u);
  EXPECT_EQ(entries->Get(0)->id(), IndexedFloatFeature::kInvalidIndex);
  EXPECT_EQ(entries->Get(1)->fingerprint(), 20u);
  EXPECT_EQ(entries->Get(1)->id(), 1u);
}

TEST(BuildFeatureLookupCacheTest, MultiBucketEviction) {
  // 4 buckets (8 entries) with hash_multiplier = 1 so top 2 bits choose bucket.
  constexpr std::uint32_t kB0A = (0u << 30) | 10u;
  constexpr std::uint32_t kB0B = (0u << 30) | 20u;
  constexpr std::uint32_t kB0C = (0u << 30) | 30u;
  constexpr std::uint32_t kB2A = (2u << 30) | 10u;
  constexpr std::uint32_t kB3A = (3u << 30) | 10u;
  constexpr std::uint32_t kB3B = (3u << 30) | 20u;
  constexpr std::uint32_t kB3C = (3u << 30) | 30u;

  const absl::flat_hash_map<std::uint32_t, IndexedFloatFeature::IndexType> dic{
      {kB0A, 0}, {kB0B, 1}, {kB0C, 2}, {kB2A, 3},
      {kB3A, 4}, {kB3B, 5}, {kB3C, 6},
  };
  const std::vector<std::uint32_t> counts{10, 30, 20, 5, 50, 50, 50};
  const std::vector<std::uint32_t> sorted_keys{kB0A, kB0B, kB2A, kB3A, kB3C};

  flatbuffers::FlatBufferBuilder fbb;
  FeatureLookupCacheOptions options{.max_entries = 8, .hash_multiplier = 1u};
  ABSL_ASSERT_OK_AND_ASSIGN(
      const auto fb_cache,
      BuildFeatureLookupCache(dic, counts, sorted_keys, options, fbb));
  fbb.Finish(fb_cache);
  const auto* cache =
      flatbuffers::GetRoot<FeatureLookupCache>(fbb.GetBufferPointer());
  ASSERT_EQ(cache->entries()->size(), 8u);
  EXPECT_GE(fbb.GetBufferMinAlignment(), 16u);
  EXPECT_EQ((cache->entries()->Data() - fbb.GetBufferPointer()) % 16, 0);

  // Bucket 0: kB0B (30, present id 1), kB0C (20, absent). kB0A (10) evicted.
  EXPECT_EQ(cache->entries()->Get(0)->fingerprint(), kB0B);
  EXPECT_EQ(cache->entries()->Get(0)->id(), 1u);
  EXPECT_EQ(cache->entries()->Get(1)->fingerprint(), kB0C);
  EXPECT_EQ(cache->entries()->Get(1)->id(), IndexedFloatFeature::kInvalidIndex);
  // Bucket 1: empty.
  EXPECT_EQ(cache->entries()->Get(2)->fingerprint(), 0u);
  EXPECT_EQ(cache->entries()->Get(2)->id(), 0u);
  EXPECT_EQ(cache->entries()->Get(3)->fingerprint(), 0u);
  EXPECT_EQ(cache->entries()->Get(3)->id(), 0u);
  // Bucket 2: kB2A (5, present id 2), empty slot 1.
  EXPECT_EQ(cache->entries()->Get(4)->fingerprint(), kB2A);
  EXPECT_EQ(cache->entries()->Get(4)->id(), 2u);
  EXPECT_EQ(cache->entries()->Get(5)->fingerprint(), 0u);
  EXPECT_EQ(cache->entries()->Get(5)->id(), 0u);
  // Bucket 3: 3-way tie at 50 -> ascending fp picks kB3A (id 3), kB3B (absent).
  EXPECT_EQ(cache->entries()->Get(6)->fingerprint(), kB3A);
  EXPECT_EQ(cache->entries()->Get(6)->id(), 3u);
  EXPECT_EQ(cache->entries()->Get(7)->fingerprint(), kB3B);
  EXPECT_EQ(cache->entries()->Get(7)->id(), IndexedFloatFeature::kInvalidIndex);
}

TEST(BuildFeatureLookupCacheTest, MutableFeatureWeightsSaveCachesHitsAndDrops) {
  absl::flat_hash_map<std::uint32_t, IndexedFloatFeature::IndexType> dic{
      {100u, 0},  // Surviving non-zero weight (becomes sorted key 1).
      {200u, 1},  // Zero-weight (dropped -> cached as kInvalidIndex).
      {300u, 2},  // Surviving non-zero weight (becomes sorted key 2).
      {0u, 3},    // Surviving non-zero weight (sorted key 0; never cached).
  };
  FloatFeatureWeightVector weights{{1.5f, 0.0f, -2.5f, 3.0f}};
  std::vector<std::uint32_t> counts{40, 100, 10, 999};

  ABSL_ASSERT_OK_AND_ASSIGN(
      auto mfw, MutableFeatureWeights::Make(
                    std::move(dic), std::move(weights),
                    FeatureIndexerHashFunction::XXHASH32, std::move(counts)));

  // Default Save() omits lookup_cache.
  {
    flatbuffers::FlatBufferBuilder fbb;
    ABSL_ASSERT_OK_AND_ASSIGN(const auto offset, mfw->Save(fbb));
    fbb.Finish(offset);
    const auto* data =
        flatbuffers::GetRoot<FeatureIndexerData>(fbb.GetBufferPointer());
    EXPECT_EQ(data->lookup_cache(), nullptr);
  }

  // Save() with max_entries == 0 omits lookup_cache.
  {
    flatbuffers::FlatBufferBuilder fbb;
    ABSL_ASSERT_OK_AND_ASSIGN(
        const auto offset,
        mfw->Save(fbb, FeatureLookupCacheOptions{.max_entries = 0}));
    fbb.Finish(offset);
    const auto* data =
        flatbuffers::GetRoot<FeatureIndexerData>(fbb.GetBufferPointer());
    EXPECT_EQ(data->lookup_cache(), nullptr);
  }

  // Save() with max_entries == 2 (single bucket) puts hottest dropped feature
  // (fp=200 -> kInvalidIndex) in slot 0 and surviving feature (fp=100 -> id 1,
  // since fp=0 is sorted key 0 and fp=100 is sorted key 1) in slot 1.
  {
    flatbuffers::FlatBufferBuilder fbb;
    ABSL_ASSERT_OK_AND_ASSIGN(
        const auto offset,
        mfw->Save(fbb, FeatureLookupCacheOptions{.max_entries = 2}));
    fbb.Finish(offset);
    const auto* data =
        flatbuffers::GetRoot<FeatureIndexerData>(fbb.GetBufferPointer());
    ASSERT_NE(data->lookup_cache(), nullptr);
    const auto* entries = data->lookup_cache()->entries();
    ASSERT_EQ(entries->size(), 2u);
    EXPECT_GE(fbb.GetBufferMinAlignment(), 16u);
    EXPECT_EQ((entries->Data() - fbb.GetBufferPointer()) % 16, 0);
    EXPECT_EQ(entries->Get(0)->fingerprint(), 200u);
    EXPECT_EQ(entries->Get(0)->id(), IndexedFloatFeature::kInvalidIndex);
    EXPECT_EQ(entries->Get(1)->fingerprint(), 100u);
    EXPECT_EQ(entries->Get(1)->id(), 1u);

    const auto fi = FeatureIndexer::New(data);
    ABSL_ASSERT_OK(fi->status());
    EXPECT_EQ(fi->idFromFingerprint(0u), 0u);
    EXPECT_EQ(fi->idFromFingerprint(100u), 1u);
    EXPECT_EQ(fi->idFromFingerprint(200u), IndexedFloatFeature::kInvalidIndex);
    EXPECT_EQ(fi->idFromFingerprint(300u), 2u);
  }

  // Empty feature_counts omits lookup_cache when options are valid, but still
  // rejects invalid options (e.g., max_entries == 1).
  {
    absl::flat_hash_map<std::uint32_t, IndexedFloatFeature::IndexType> dic2{
        {10u, 0}};
    FloatFeatureWeightVector weights2{{1.0f}};
    ABSL_ASSERT_OK_AND_ASSIGN(
        auto mfw_no_counts,
        MutableFeatureWeights::Make(std::move(dic2), std::move(weights2),
                                    FeatureIndexerHashFunction::XXHASH32));
    flatbuffers::FlatBufferBuilder fbb;
    ABSL_ASSERT_OK_AND_ASSIGN(
        const auto offset,
        mfw_no_counts->Save(fbb, FeatureLookupCacheOptions{.max_entries = 8}));
    fbb.Finish(offset);
    const auto* data =
        flatbuffers::GetRoot<FeatureIndexerData>(fbb.GetBufferPointer());
    EXPECT_EQ(data->lookup_cache(), nullptr);

    EXPECT_EQ(
        mfw_no_counts->Save(fbb, FeatureLookupCacheOptions{.max_entries = 1})
            .status()
            .code(),
        absl::StatusCode::kInvalidArgument);
  }

  // All-zero counts (or only fp == 0 having positive count) omit lookup_cache.
  {
    absl::flat_hash_map<std::uint32_t, IndexedFloatFeature::IndexType> dic3{
        {0u, 0}, {10u, 1}};
    FloatFeatureWeightVector weights3{{1.0f, 2.0f}};
    std::vector<std::uint32_t> counts3{50, 0};
    ABSL_ASSERT_OK_AND_ASSIGN(
        auto mfw_zero_counts,
        MutableFeatureWeights::Make(std::move(dic3), std::move(weights3),
                                    FeatureIndexerHashFunction::XXHASH32,
                                    std::move(counts3)));
    flatbuffers::FlatBufferBuilder fbb;
    ABSL_ASSERT_OK_AND_ASSIGN(
        const auto offset, mfw_zero_counts->Save(fbb, FeatureLookupCacheOptions{
                                                          .max_entries = 8}));
    fbb.Finish(offset);
    const auto* data =
        flatbuffers::GetRoot<FeatureIndexerData>(fbb.GetBufferPointer());
    EXPECT_EQ(data->lookup_cache(), nullptr);
  }

  // Mismatched feature_counts size is rejected by MutableFeatureWeights::Make.
  {
    absl::flat_hash_map<std::uint32_t, IndexedFloatFeature::IndexType> dic4{
        {10u, 0}, {20u, 1}};
    FloatFeatureWeightVector weights4{{1.0f, 2.0f}};
    std::vector<std::uint32_t> bad_counts{5};
    EXPECT_EQ(MutableFeatureWeights::Make(std::move(dic4), std::move(weights4),
                                          FeatureIndexerHashFunction::XXHASH32,
                                          std::move(bad_counts))
                  .status()
                  .code(),
              absl::StatusCode::kInvalidArgument);
  }
}

TEST(BuildFeatureLookupCacheTest, RemapFeatureLookupCacheUpdatesAndPrunesIds) {
  const std::vector<std::uint32_t> orig_keys{10, 20, 30, 40};
  const FloatFeatureWeightVector orig_weights{{1.0f, 2.0f, 3.0f, 4.0f}};
  const absl::flat_hash_map<std::uint32_t, IndexedFloatFeature::IndexType> dic{
      {10u, 0}, {20u, 1}, {40u, 2}, {999u, 3}};
  const std::vector<std::uint32_t> counts{50, 40, 30, 60};

  flatbuffers::FlatBufferBuilder cached_fbb;
  FeatureLookupCacheOptions options;
  options.max_entries = 8;
  options.hash_multiplier = 0x13579BDFu;
  ABSL_ASSERT_OK_AND_ASSIGN(
      const auto fb_cache,
      BuildFeatureLookupCache(dic, counts, orig_keys, options, cached_fbb));
  ABSL_ASSERT_OK_AND_ASSIGN(
      const auto cached_offset,
      BuildFeatureIndexerDataFromVectors(orig_keys, orig_weights,
                                         FeatureIndexerHashFunction::XXHASH32,
                                         cached_fbb, fb_cache));
  cached_fbb.Finish(cached_offset);
  const auto* cached_data =
      flatbuffers::GetRoot<FeatureIndexerData>(cached_fbb.GetBufferPointer());
  ASSERT_NE(cached_data->lookup_cache(), nullptr);

  // Prune keys 10 and 30, leaving sorted keys {20, 40} at new indices {0, 1}.
  const std::vector<std::uint32_t> pruned_keys{20, 40};
  const FloatFeatureWeightVector pruned_weights{{2.0f, 4.0f}};
  flatbuffers::FlatBufferBuilder remapped_fbb;
  ABSL_ASSERT_OK_AND_ASSIGN(
      const auto remapped_cache,
      RemapFeatureLookupCache(*cached_data->lookup_cache(), pruned_keys,
                              remapped_fbb));
  ABSL_ASSERT_OK_AND_ASSIGN(
      const auto remapped_offset,
      BuildFeatureIndexerDataFromVectors(pruned_keys, pruned_weights,
                                         FeatureIndexerHashFunction::XXHASH32,
                                         remapped_fbb, remapped_cache));
  remapped_fbb.Finish(remapped_offset);
  const auto* remapped_data =
      flatbuffers::GetRoot<FeatureIndexerData>(remapped_fbb.GetBufferPointer());

  ASSERT_NE(remapped_data->lookup_cache(), nullptr);
  EXPECT_EQ(remapped_data->lookup_cache()->hash_multiplier(), 0x13579BDFu);
  const auto* entries = remapped_data->lookup_cache()->entries();
  ASSERT_EQ(entries->size(), 8u);
  EXPECT_GE(remapped_fbb.GetBufferMinAlignment(), 16u);
  EXPECT_EQ((entries->Data() - remapped_fbb.GetBufferPointer()) % 16, 0);

  // Verify every slot preserved its fingerprint and updated its id.
  for (std::size_t i = 0; i < entries->size(); ++i) {
    const std::uint32_t orig_fp =
        cached_data->lookup_cache()->entries()->Get(i)->fingerprint();
    const std::uint32_t new_fp = entries->Get(i)->fingerprint();
    const std::uint32_t new_id = entries->Get(i)->id();
    EXPECT_EQ(new_fp, orig_fp);
    if (new_fp == 0u) {
      EXPECT_EQ(new_id, 0u);
    } else if (new_fp == 20u) {
      EXPECT_EQ(new_id, 0u);
    } else if (new_fp == 40u) {
      EXPECT_EQ(new_id, 1u);
    } else {
      EXPECT_EQ(new_id, IndexedFloatFeature::kInvalidIndex);
    }
  }

  const auto fi = FeatureIndexer::New(remapped_data);
  ABSL_ASSERT_OK(fi->status());
  EXPECT_EQ(fi->idFromFingerprint(10u), IndexedFloatFeature::kInvalidIndex);
  EXPECT_EQ(fi->idFromFingerprint(20u), 0u);
  EXPECT_EQ(fi->idFromFingerprint(30u), IndexedFloatFeature::kInvalidIndex);
  EXPECT_EQ(fi->idFromFingerprint(40u), 1u);
  EXPECT_EQ(fi->idFromFingerprint(999u), IndexedFloatFeature::kInvalidIndex);

  // Remapping against empty sorted_keys marks every non-empty slot
  // kInvalidIndex while leaving empty (0, 0) slots untouched.
  flatbuffers::FlatBufferBuilder empty_fbb;
  ABSL_ASSERT_OK_AND_ASSIGN(
      const auto empty_remapped_cache,
      RemapFeatureLookupCache(*cached_data->lookup_cache(), {}, empty_fbb));
  empty_fbb.Finish(empty_remapped_cache);
  const auto* empty_cache =
      flatbuffers::GetRoot<FeatureLookupCache>(empty_fbb.GetBufferPointer());
  ASSERT_EQ(empty_cache->entries()->size(), 8u);
  for (std::size_t i = 0; i < empty_cache->entries()->size(); ++i) {
    const std::uint32_t fp = empty_cache->entries()->Get(i)->fingerprint();
    const std::uint32_t id = empty_cache->entries()->Get(i)->id();
    if (fp == 0u) {
      EXPECT_EQ(id, 0u);
    } else {
      EXPECT_EQ(id, IndexedFloatFeature::kInvalidIndex);
    }
  }
}

TEST(BuildFeatureLookupCacheTest, CopyPreservesCache) {
  const std::vector<std::uint32_t> keys{5, 15, 25};
  const FloatFeatureWeightVector weights{{0.5f, 1.5f, 2.5f}};
  const absl::flat_hash_map<std::uint32_t, IndexedFloatFeature::IndexType> dic{
      {5u, 0}, {15u, 1}, {77u, 2}};
  const std::vector<std::uint32_t> counts{10, 20, 30};

  flatbuffers::FlatBufferBuilder cached_fbb;
  FeatureLookupCacheOptions options;
  options.max_entries = 8;
  options.hash_multiplier = 0x12345679u;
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

  // CopyFeatureIndexerData preserves lookup_cache verbatim.
  flatbuffers::FlatBufferBuilder copied_fbb;
  copied_fbb.Finish(CopyFeatureIndexerData(*cached_data, copied_fbb));
  const auto* copied_data =
      flatbuffers::GetRoot<FeatureIndexerData>(copied_fbb.GetBufferPointer());
  ASSERT_NE(copied_data->lookup_cache(), nullptr);
  EXPECT_EQ(copied_data->lookup_cache()->hash_multiplier(), 0x12345679u);
  ASSERT_EQ(copied_data->lookup_cache()->entries()->size(),
            cached_data->lookup_cache()->entries()->size());
  EXPECT_GE(copied_fbb.GetBufferMinAlignment(), 16u);
  EXPECT_EQ((copied_data->lookup_cache()->entries()->Data() -
             copied_fbb.GetBufferPointer()) %
                16,
            0);
  for (std::size_t i = 0; i < copied_data->lookup_cache()->entries()->size();
       ++i) {
    EXPECT_EQ(copied_data->lookup_cache()->entries()->Get(i)->fingerprint(),
              cached_data->lookup_cache()->entries()->Get(i)->fingerprint());
    EXPECT_EQ(copied_data->lookup_cache()->entries()->Get(i)->id(),
              cached_data->lookup_cache()->entries()->Get(i)->id());
  }
}

TEST(BuildFeatureLookupCacheTest, InvalidOptionsRejected) {
  const absl::flat_hash_map<std::uint32_t, IndexedFloatFeature::IndexType> dic{
      {1u, 0}, {2u, 1}};
  const std::vector<std::uint32_t> counts{10, 20};
  const std::vector<std::uint32_t> sorted_keys{1, 2};
  flatbuffers::FlatBufferBuilder fbb;

  // Unsorted sorted_keys rejected.
  EXPECT_THAT(
      BuildFeatureLookupCache(dic, counts, {2u, 1u},
                              FeatureLookupCacheOptions{.max_entries = 8}, fbb),
      ::testing::Not(::absl_testing::IsOk()));
  // hash_multiplier == 0 -> InvalidArgumentError.
  EXPECT_EQ(
      ValidateLookupCacheOptions(
          FeatureLookupCacheOptions{.max_entries = 8, .hash_multiplier = 0})
          .code(),
      absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(BuildFeatureLookupCache(dic, counts, sorted_keys,
                                    FeatureLookupCacheOptions{
                                        .max_entries = 8, .hash_multiplier = 0},
                                    fbb)
                .status()
                .code(),
            absl::StatusCode::kInvalidArgument);
  // max_entries == 1 -> InvalidArgumentError.
  EXPECT_EQ(
      ValidateLookupCacheOptions(FeatureLookupCacheOptions{.max_entries = 1})
          .code(),
      absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(
      BuildFeatureLookupCache(dic, counts, sorted_keys,
                              FeatureLookupCacheOptions{.max_entries = 1}, fbb)
          .status()
          .code(),
      absl::StatusCode::kInvalidArgument);
  // Exceeds 2 * kMaxBuildLookupCacheBuckets (even by 1) ->
  // InvalidArgumentError.
  const std::size_t too_large = kMaxBuildLookupCacheBuckets * 2 + 1;
  EXPECT_EQ(ValidateLookupCacheOptions(
                FeatureLookupCacheOptions{.max_entries = too_large})
                .code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(BuildFeatureLookupCache(
                dic, counts, sorted_keys,
                FeatureLookupCacheOptions{.max_entries = too_large}, fbb)
                .status()
                .code(),
            absl::StatusCode::kInvalidArgument);
  // Boundary 2 * kMaxBuildLookupCacheBuckets and 0 are valid.
  ABSL_EXPECT_OK(ValidateLookupCacheOptions(FeatureLookupCacheOptions{
      .max_entries = kMaxBuildLookupCacheBuckets * 2}));
  ABSL_EXPECT_OK(
      ValidateLookupCacheOptions(FeatureLookupCacheOptions{.max_entries = 0}));
}

TEST(BuildFeatureLookupCacheTest, RemapRejectsInvalidCacheAndUnsortedKeys) {
  auto make_raw_cache = [](bool include_entries, std::size_t num_entries,
                           std::uint32_t hash_multiplier,
                           flatbuffers::FlatBufferBuilder& fbb) {
    flatbuffers::Offset<flatbuffers::Vector<const FeatureLookupCacheEntry*>>
        fb_entries;
    if (include_entries) {
      std::vector<FeatureLookupCacheEntry> entries(
          num_entries, FeatureLookupCacheEntry(0, 0));
      fb_entries = fbb.CreateVectorOfStructs(entries);
    }
    fbb.Finish(CreateFeatureLookupCache(fbb, fb_entries, hash_multiplier));
    return flatbuffers::GetRoot<FeatureLookupCache>(fbb.GetBufferPointer());
  };

  flatbuffers::FlatBufferBuilder out_fbb;
  // Unsorted sorted_keys rejected on a valid cache.
  {
    flatbuffers::FlatBufferBuilder in_fbb;
    const auto* valid_cache = make_raw_cache(
        /*include_entries=*/true, 4, kDefaultLookupCacheHashMultiplier, in_fbb);
    EXPECT_THAT(RemapFeatureLookupCache(*valid_cache, {20u, 10u}, out_fbb),
                ::testing::Not(::absl_testing::IsOk()));
  }
  // Missing entries.
  {
    flatbuffers::FlatBufferBuilder in_fbb;
    const auto* bad = make_raw_cache(
        /*include_entries=*/false, 0, kDefaultLookupCacheHashMultiplier,
        in_fbb);
    EXPECT_THAT(RemapFeatureLookupCache(*bad, {10u}, out_fbb),
                ::testing::Not(::absl_testing::IsOk()));
  }
  // Odd entry count.
  {
    flatbuffers::FlatBufferBuilder in_fbb;
    const auto* bad = make_raw_cache(
        /*include_entries=*/true, 3, kDefaultLookupCacheHashMultiplier, in_fbb);
    EXPECT_THAT(RemapFeatureLookupCache(*bad, {10u}, out_fbb),
                ::testing::Not(::absl_testing::IsOk()));
  }
  // Non-power-of-two bucket count (6 entries = 3 buckets).
  {
    flatbuffers::FlatBufferBuilder in_fbb;
    const auto* bad = make_raw_cache(
        /*include_entries=*/true, 6, kDefaultLookupCacheHashMultiplier, in_fbb);
    EXPECT_THAT(RemapFeatureLookupCache(*bad, {10u}, out_fbb),
                ::testing::Not(::absl_testing::IsOk()));
  }
  // hash_multiplier == 0.
  {
    flatbuffers::FlatBufferBuilder in_fbb;
    const auto* bad = make_raw_cache(/*include_entries=*/true, 4, 0u, in_fbb);
    EXPECT_THAT(RemapFeatureLookupCache(*bad, {10u}, out_fbb),
                ::testing::Not(::absl_testing::IsOk()));
  }
}

TEST(BuildFeatureLookupCacheTest, MutableFeatureWeightsBuildLookupCache) {
  absl::flat_hash_map<std::uint32_t, IndexedFloatFeature::IndexType> dic{
      {100u, 0},
      {200u, 1},
      {300u, 2},
      {400u, 3},
  };
  FloatFeatureWeightVector weights{{1.0f, 2.0f, 3.0f, 4.0f}};
  std::vector<std::uint32_t> counts{30, 100, 50, 10};

  ABSL_ASSERT_OK_AND_ASSIGN(
      auto mfw, MutableFeatureWeights::Make(
                    std::move(dic), std::move(weights),
                    FeatureIndexerHashFunction::FARMHASH32, std::move(counts)));

  // Prune keys 200 and 400 so surviving keys {100, 300} map to indices {0, 1}.
  const std::vector<std::uint32_t> pruned_keys{100u, 300u};
  const FloatFeatureWeightVector pruned_weights{{1.0f, 3.0f}};

  // Disabled options return an empty offset.
  {
    flatbuffers::FlatBufferBuilder fbb;
    ABSL_ASSERT_OK_AND_ASSIGN(
        const auto fb_cache,
        mfw->BuildLookupCache(
            pruned_keys, FeatureLookupCacheOptions{.max_entries = 0}, fbb));
    EXPECT_TRUE(fb_cache.IsNull());
  }

  // Single 2-slot bucket puts hottest pruned key (fp=200 -> kInvalidIndex) in
  // slot 0 and hottest surviving key (fp=300 -> new index 1) in slot 1.
  {
    flatbuffers::FlatBufferBuilder fbb;
    ABSL_ASSERT_OK_AND_ASSIGN(
        const auto fb_cache,
        mfw->BuildLookupCache(pruned_keys,
                              FeatureLookupCacheOptions{
                                  .max_entries = 2,
                                  .hash_multiplier = 0x13579BDFu,
                              },
                              fbb));
    EXPECT_FALSE(fb_cache.IsNull());
    ABSL_ASSERT_OK_AND_ASSIGN(
        const auto offset,
        BuildFeatureIndexerDataFromVectors(
            pruned_keys, pruned_weights, FeatureIndexerHashFunction::FARMHASH32,
            fbb, fb_cache));
    fbb.Finish(offset);
    const auto* data =
        flatbuffers::GetRoot<FeatureIndexerData>(fbb.GetBufferPointer());
    ASSERT_NE(data->lookup_cache(), nullptr);
    EXPECT_EQ(data->lookup_cache()->hash_multiplier(), 0x13579BDFu);
    const auto* entries = data->lookup_cache()->entries();
    ASSERT_EQ(entries->size(), 2u);
    EXPECT_GE(fbb.GetBufferMinAlignment(), 16u);
    EXPECT_EQ((entries->Data() - fbb.GetBufferPointer()) % 16, 0);
    EXPECT_EQ(entries->Get(0)->fingerprint(), 200u);
    EXPECT_EQ(entries->Get(0)->id(), IndexedFloatFeature::kInvalidIndex);
    EXPECT_EQ(entries->Get(1)->fingerprint(), 300u);
    EXPECT_EQ(entries->Get(1)->id(), 1u);

    const auto fi = FeatureIndexer::New(data);
    ABSL_ASSERT_OK(fi->status());
    EXPECT_EQ(fi->lookup_cache_size(), 2u);
    EXPECT_EQ(fi->idFromFingerprint(100u), 0u);
    EXPECT_EQ(fi->idFromFingerprint(200u), IndexedFloatFeature::kInvalidIndex);
    EXPECT_EQ(fi->idFromFingerprint(300u), 1u);
    EXPECT_EQ(fi->idFromFingerprint(400u), IndexedFloatFeature::kInvalidIndex);
  }

  // Invalid MutableFeatureWeights returns its error status.
  {
    MutableFeatureWeights invalid_mfw(
        absl::flat_hash_map<std::uint32_t, IndexedFloatFeature::IndexType>{
            {10u, 0}, {20u, 1}},
        FloatFeatureWeightVector{{1.0f}},
        FeatureIndexerHashFunction::FARMHASH32);
    ASSERT_FALSE(invalid_mfw.status().ok());
    flatbuffers::FlatBufferBuilder fbb;
    EXPECT_EQ(
        invalid_mfw
            .BuildLookupCache(pruned_keys,
                              FeatureLookupCacheOptions{.max_entries = 2}, fbb)
            .status()
            .code(),
        absl::StatusCode::kInvalidArgument);
  }
}

}  // namespace
}  // namespace subako_nlp
