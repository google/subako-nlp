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

#ifndef SUBAKO_NLP_STRUCTURED_PERCEPTRON_FEATURE_INDEXER_BUILD_H_
#define SUBAKO_NLP_STRUCTURED_PERCEPTRON_FEATURE_INDEXER_BUILD_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "flatbuffers/vector.h"
#include "gloop/strings/numbers.h"
#include "gloop/util/status/ret_check.h"
#include "subako_nlp/structured_perceptron/feature.h"
#include "subako_nlp/structured_perceptron/feature_indexer.lite.fbs.h"

namespace subako_nlp {

inline constexpr std::uint32_t kDefaultLookupCacheHashMultiplier = 0x9E3779B1u;
// Builder cap (2^24 buckets = 256 MiB serialized cache, ~512 MiB during
// construction), tighter than `kMaxLookupCacheBuckets` (2^26) for load/remap.
inline constexpr std::size_t kMaxBuildLookupCacheBuckets = std::size_t{1} << 24;

struct FeatureLookupCacheOptions {
  // Maximum number of cache entries (slots) in the 2-way cache. Rounded down
  // to `2 * floor_pow2(max_entries / 2)`. Must be 0 (disabled) or in
  // `[2, 2 * kMaxBuildLookupCacheBuckets]`. Defaults to 0 (disabled).
  std::size_t max_entries = 0;
  // 32-bit hash multiplier (defaults to Fibonacci hashing constant). Must be
  // non-zero.
  std::uint32_t hash_multiplier = kDefaultLookupCacheHashMultiplier;
};

// Validates `options` for building a static 2-way `FeatureLookupCache`.
// `max_entries == 0` is valid and disables cache generation. Returns
// `InvalidArgumentError` if `hash_multiplier == 0`, `max_entries == 1`, or
// `max_entries > 2 * kMaxBuildLookupCacheBuckets`.
absl::Status ValidateLookupCacheOptions(
    const FeatureLookupCacheOptions& options);

flatbuffers::Offset<flatbuffers::Vector<std::uint8_t>> BuildFeatureKeysData(
    const std::vector<IndexedFloatFeature::IndexType>& keys,
    flatbuffers::FlatBufferBuilder& fbb);

// TODO: Remove once callers migrate to FlatBufferBuilder&.
flatbuffers::Offset<flatbuffers::Vector<std::uint8_t>> BuildFeatureKeysData(
    const std::vector<IndexedFloatFeature::IndexType>& keys,
    flatbuffers::FlatBufferBuilder* fbb);

// Copies the given `FeatureIndexerData` (including `lookup_cache` if present)
// to the given `FlatBufferBuilder`.
flatbuffers::Offset<FeatureIndexerData> CopyFeatureIndexerData(
    const FeatureIndexerData& data, flatbuffers::FlatBufferBuilder& fbb);

// TODO: Remove once callers migrate to FlatBufferBuilder&.
flatbuffers::Offset<FeatureIndexerData> CopyFeatureIndexerData(
    const FeatureIndexerData& data, flatbuffers::FlatBufferBuilder* fbb);

// Copies data.keys().
flatbuffers::Offset<flatbuffers::Vector<std::uint8_t>> CopyFeatureKeysData(
    const FeatureIndexerData& data, flatbuffers::FlatBufferBuilder& fbb);

// TODO: Remove once callers migrate to FlatBufferBuilder&.
flatbuffers::Offset<flatbuffers::Vector<std::uint8_t>> CopyFeatureKeysData(
    const FeatureIndexerData& data, flatbuffers::FlatBufferBuilder* fbb);

// Copies data.weights().
flatbuffers::Offset<void> CopyFeatureWeightsData(
    const FeatureIndexerData& data, flatbuffers::FlatBufferBuilder& fbb);

// TODO: Remove once callers migrate to FlatBufferBuilder&.
flatbuffers::Offset<void> CopyFeatureWeightsData(
    const FeatureIndexerData& data, flatbuffers::FlatBufferBuilder* fbb);

// Copies data.lookup_cache() if present, preserving 16-byte alignment and
// hash multiplier.
flatbuffers::Offset<FeatureLookupCache> CopyFeatureLookupCache(
    const FeatureIndexerData& data, flatbuffers::FlatBufferBuilder& fbb);

// Builds a 2-way static `FeatureLookupCache` from `(dic, feature_counts)` by
// keeping the top 2 fingerprints per bucket (by descending count, tie-breaking
// by ascending fingerprint) and resolving each surviving fingerprint against
// `sorted_keys` via binary search.
//
// Fingerprints absent from `sorted_keys` (such as zero-weight features dropped
// during export) are cached with `IndexedFloatFeature::kInvalidIndex`.
// Fingerprint `0` and entries with `count == 0` are ignored. Returns an empty
// offset (`{0}`) if `options.max_entries == 0`, `feature_counts.empty()`, or
// no non-zero fingerprint has a positive count.
absl::StatusOr<flatbuffers::Offset<FeatureLookupCache>> BuildFeatureLookupCache(
    const absl::flat_hash_map<std::uint32_t, IndexedFloatFeature::IndexType>&
        dic,
    absl::Span<const std::uint32_t> feature_counts,
    absl::Span<const std::uint32_t> sorted_keys,
    const FeatureLookupCacheOptions& options,
    flatbuffers::FlatBufferBuilder& fbb);

// Re-resolves every non-empty slot in `old_cache` against `sorted_keys` via
// binary search, updating surviving keys to their new indices and pruned keys
// to `IndexedFloatFeature::kInvalidIndex`. Preserves bucket layout, slot
// ordering, hash multiplier, and 16-byte alignment.
absl::StatusOr<flatbuffers::Offset<FeatureLookupCache>> RemapFeatureLookupCache(
    const FeatureLookupCache& old_cache,
    absl::Span<const std::uint32_t> sorted_keys,
    flatbuffers::FlatBufferBuilder& fbb);

template <typename DebugFeature = std::string>
absl::Status FeatureIndexMapToVectors(
    const absl::flat_hash_map<std::uint32_t, IndexedFloatFeature::IndexType>&
        dic,
    const FloatFeatureWeightVector& weight_vector,
    std::vector<uint32_t>& out_keys, FloatFeatureWeightVector& out_weights,
    std::vector<absl::InlinedVector<DebugFeature, 1>>* debug_features_opt =
        nullptr) {
  if (debug_features_opt != nullptr) {
    RET_CHECK_EQ(dic.size(), debug_features_opt->size());
  }

  // Filter out zero weights, sort, and copy.
  std::vector<std::pair<std::uint32_t, float>> nonzero;
  std::vector<std::pair<std::uint32_t, std::size_t>> debug_indices;
  for (const auto [fp, idx] : dic) {
    const float w = weight_vector[idx];
    if (w == 0.0) continue;
    nonzero.emplace_back(fp, w);
    if (debug_features_opt != nullptr) debug_indices.emplace_back(fp, idx);
  }
  absl::c_sort(nonzero);

  // Prune and re-order the debug features.
  if (debug_features_opt != nullptr) {
    absl::c_sort(debug_indices);
    auto& debug_features = *debug_features_opt;
    std::vector<absl::InlinedVector<DebugFeature, 1>> result;
    result.reserve(debug_indices.size());
    for (const auto& [_, idx] : debug_indices) {
      result.push_back(std::move(debug_features[idx]));
    }
    debug_features.resize(debug_indices.size());
    for (std::size_t i = 0; i < debug_indices.size(); ++i)
      debug_features[i] = std::move(result[i]);
  }

  LOG(INFO) << "Exporting " << strings::SimpleItoaWithCommas(nonzero.size())
            << " non-zero weights of "
            << strings::SimpleItoaWithCommas(dic.size());
  out_keys.reserve(nonzero.size());
  out_weights.reserve(nonzero.size());
  for (const auto [k, w] : nonzero) {
    out_keys.push_back(k);
    out_weights.push_back(w);
  }
  return absl::OkStatus();
}

// Requires: `keys` must be sorted in non-decreasing order.
absl::StatusOr<flatbuffers::Offset<FeatureIndexerData>>
BuildFeatureIndexerDataFromVectors(
    const std::vector<uint32_t>& keys, const FloatFeatureWeightVector& weights,
    FeatureIndexerHashFunction hash_fn, flatbuffers::FlatBufferBuilder& fbb,
    flatbuffers::Offset<FeatureLookupCache> lookup_cache = {0});

// TODO: Remove once callers migrate to FlatBufferBuilder&.
absl::StatusOr<flatbuffers::Offset<FeatureIndexerData>>
BuildFeatureIndexerDataFromVectors(
    const std::vector<uint32_t>& keys, const FloatFeatureWeightVector& weights,
    FeatureIndexerHashFunction hash_fn, flatbuffers::FlatBufferBuilder* fbb,
    flatbuffers::Offset<FeatureLookupCache> lookup_cache = {0});

// Builds `FeatureIndexerData` (for use with `FeatureIndexer`).
//
// If `debug_features` are given, they will be re-ordered as per the final
// save order.
//
// `lookup_cache_options` is validated unconditionally. If
// `lookup_cache_options.max_entries > 0` and `feature_counts` is non-empty,
// populates a 2-way static `FeatureLookupCache` directly from
// `(dic, feature_counts)` resolved against the exported keys (omitting the
// cache if no non-zero fingerprint has a positive count).
//
// `DebugFeature` can be any moveable type.
template <typename DebugFeature = std::string>
absl::StatusOr<flatbuffers::Offset<FeatureIndexerData>> BuildFeatureIndexerData(
    const absl::flat_hash_map<std::uint32_t, IndexedFloatFeature::IndexType>&
        dic,
    const FloatFeatureWeightVector& weight_vector,
    FeatureIndexerHashFunction hash_fn, flatbuffers::FlatBufferBuilder& fbb,
    std::vector<absl::InlinedVector<DebugFeature, 1>>* debug_features_opt =
        nullptr,
    absl::Span<const std::uint32_t> feature_counts = {},
    FeatureLookupCacheOptions lookup_cache_options = {}) {
  ABSL_RETURN_IF_ERROR(ValidateLookupCacheOptions(lookup_cache_options));
  std::vector<uint32_t> keys;
  FloatFeatureWeightVector weights;
  ABSL_RETURN_IF_ERROR(FeatureIndexMapToVectors(dic, weight_vector, keys,
                                                weights, debug_features_opt));
  flatbuffers::Offset<FeatureLookupCache> fb_cache;
  if (lookup_cache_options.max_entries > 0 && !feature_counts.empty()) {
    ABSL_ASSIGN_OR_RETURN(fb_cache,
                          BuildFeatureLookupCache(dic, feature_counts, keys,
                                                  lookup_cache_options, fbb));
  }
  return BuildFeatureIndexerDataFromVectors(keys, weights, hash_fn, fbb,
                                            fb_cache);
}

// TODO: Remove once callers migrate to FlatBufferBuilder&.
template <typename DebugFeature = std::string>
absl::StatusOr<flatbuffers::Offset<FeatureIndexerData>> BuildFeatureIndexerData(
    const absl::flat_hash_map<std::uint32_t, IndexedFloatFeature::IndexType>&
        dic,
    const FloatFeatureWeightVector& weight_vector,
    FeatureIndexerHashFunction hash_fn, flatbuffers::FlatBufferBuilder* fbb,
    std::vector<absl::InlinedVector<DebugFeature, 1>>* debug_features_opt =
        nullptr,
    absl::Span<const std::uint32_t> feature_counts = {},
    FeatureLookupCacheOptions lookup_cache_options = {}) {
  RET_CHECK_NE(fbb, nullptr);
  return BuildFeatureIndexerData<DebugFeature>(
      dic, weight_vector, hash_fn, *fbb, debug_features_opt, feature_counts,
      lookup_cache_options);
}

absl::Status LoadFeatureIndexerData(
    const FeatureIndexerData* feature_indexer_data,
    absl::flat_hash_map<std::uint32_t, IndexedFloatFeature::IndexType>& dic,
    FloatFeatureWeightVector& weight_vector,
    FeatureIndexerHashFunction& hash_fn);

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_STRUCTURED_PERCEPTRON_FEATURE_INDEXER_BUILD_H_
