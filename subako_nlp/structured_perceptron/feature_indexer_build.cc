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
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/numeric/bits.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "flatbuffers/vector.h"
#include "gloop/util/coding/elias_fano/coding.h"
#include "gloop/util/coding/elias_fano/options.h"
#include "gloop/util/status/ret_check.h"
#include "subako_nlp/flatbuffers/flatbuffers_build.h"
#include "subako_nlp/structured_perceptron/feature.h"
#include "subako_nlp/structured_perceptron/feature_indexer.h"
#include "subako_nlp/structured_perceptron/feature_indexer.lite.fbs.h"

namespace subako_nlp {

namespace {
constexpr std::uint8_t kEliasFanoAlignment = 8;
constexpr std::size_t kLookupCacheAlignment = 16;

// Two-slot bucket maintaining the top 2 fingerprints by (count DESC, fp ASC).
struct TwoWayBucket {
  std::uint32_t fp[2] = {0, 0};
  std::uint32_t count[2] = {0, 0};

  void Offer(std::uint32_t cand_fp, std::uint32_t cand_count) {
    if (cand_fp == 0 || cand_count == 0) return;
    DCHECK_NE(fp[0], cand_fp);
    DCHECK_NE(fp[1], cand_fp);
    if (cand_count < count[1] || (cand_count == count[1] && cand_fp >= fp[1])) {
      return;
    }
    if (cand_count > count[0] || (cand_count == count[0] && cand_fp < fp[0])) {
      fp[1] = fp[0];
      count[1] = count[0];
      fp[0] = cand_fp;
      count[0] = cand_count;
    } else {
      fp[1] = cand_fp;
      count[1] = cand_count;
    }
  }
};

std::size_t BucketIndex(std::uint32_t fp, std::uint32_t hash_multiplier,
                        std::uint8_t shift) {
  const std::uint32_t hashed = fp * hash_multiplier;
  // Widen to uint64_t so shifting by 32 when num_buckets == 1 avoids UB.
  return static_cast<std::size_t>(std::uint64_t{hashed} >> shift);
}

flatbuffers::Offset<FeatureLookupCache> SerializeLookupCache(
    absl::Span<const FeatureLookupCacheEntry> entries,
    std::uint32_t hash_multiplier, flatbuffers::FlatBufferBuilder& fbb) {
  fbb.ForceVectorAlignment(entries.size(), sizeof(FeatureLookupCacheEntry),
                           kLookupCacheAlignment);
  const auto fb_entries =
      fbb.CreateVectorOfStructs(entries.data(), entries.size());
  return CreateFeatureLookupCache(fbb, fb_entries, hash_multiplier);
}

std::uint32_t LookupInSortedKeys(absl::Span<const std::uint32_t> sorted_keys,
                                 std::uint32_t fp) {
  const auto it = absl::c_lower_bound(sorted_keys, fp);
  if (it != sorted_keys.end() && *it == fp) {
    return static_cast<std::uint32_t>(it - sorted_keys.begin());
  }
  return IndexedFloatFeature::kInvalidIndex;
}
}  // namespace

absl::Status ValidateLookupCacheOptions(
    const FeatureLookupCacheOptions& options) {
  if (options.hash_multiplier == 0) {
    return absl::InvalidArgumentError(
        "FeatureLookupCacheOptions::hash_multiplier must be non-zero");
  }
  if (options.max_entries == 0) {
    return absl::OkStatus();
  }
  if (options.max_entries == 1) {
    return absl::InvalidArgumentError(
        "FeatureLookupCacheOptions::max_entries must be 0 or >= 2");
  }
  if (options.max_entries > kMaxBuildLookupCacheBuckets * 2) {
    return absl::InvalidArgumentError(absl::StrCat(
        "FeatureLookupCacheOptions::max_entries exceeds maximum (",
        kMaxBuildLookupCacheBuckets * 2, "): ", options.max_entries));
  }
  return absl::OkStatus();
}

flatbuffers::Offset<flatbuffers::Vector<std::uint8_t>> BuildFeatureKeysData(
    const std::vector<IndexedFloatFeature::IndexType>& keys,
    flatbuffers::FlatBufferBuilder& fbb) {
  DCHECK(absl::c_is_sorted(keys));

  // Indexes for both `IteratorAt` and `LowerBound`.
  elias_fano::Encoder2 encoder(static_cast<elias_fano::Options::Index>(
      elias_fano::Options::ZEROS | elias_fano::Options::ONES));
  for (auto key : keys) {
    bool is_sorted = encoder.Append(key);
    DCHECK(is_sorted);
  }
  absl::string_view encoded = encoder.Finalize();
  fbb.ForceVectorAlignment(encoded.size(), sizeof(uint8_t),
                           kEliasFanoAlignment);
  return fbb.CreateVector(reinterpret_cast<const uint8_t*>(encoded.data()),
                          encoded.size());
}

flatbuffers::Offset<flatbuffers::Vector<std::uint8_t>> BuildFeatureKeysData(
    const std::vector<IndexedFloatFeature::IndexType>& keys,
    flatbuffers::FlatBufferBuilder* fbb) {
  CHECK(fbb != nullptr);
  return BuildFeatureKeysData(keys, *fbb);
}

flatbuffers::Offset<flatbuffers::Vector<std::uint8_t>> CopyFeatureKeysData(
    const FeatureIndexerData& data, flatbuffers::FlatBufferBuilder& fbb) {
  return CreateVectorFromVector(data.keys(), &fbb, kEliasFanoAlignment);
}

flatbuffers::Offset<flatbuffers::Vector<std::uint8_t>> CopyFeatureKeysData(
    const FeatureIndexerData& data, flatbuffers::FlatBufferBuilder* fbb) {
  CHECK(fbb != nullptr);
  return CopyFeatureKeysData(data, *fbb);
}

flatbuffers::Offset<void> CopyFeatureWeightsData(
    const FeatureIndexerData& data, flatbuffers::FlatBufferBuilder& fbb) {
  switch (data.weights_type()) {
    case FeatureWeightsData::FeatureWeightsFloats:
      return CreateFeatureWeightsFloats(
                 fbb,
                 CreateVectorFromVector(
                     data.weights_as_FeatureWeightsFloats()->weights(), &fbb))
          .Union();
    case FeatureWeightsData::FeatureWeightsQuantizedFixed8: {
      const auto& weights = *data.weights_as_FeatureWeightsQuantizedFixed8();
      const auto fb_codebook = CreateVectorFromVector(weights.codebook(), &fbb);
      const auto fb_indices =
          CreateVectorFromVector(weights.weight_indices(), &fbb,
                                 /*alignment=*/1);
      return CreateFeatureWeightsQuantizedFixed8(fbb, fb_codebook, fb_indices)
          .Union();
    }
    case FeatureWeightsData::FeatureWeightsQuantizedFixed16: {
      const auto& weights = *data.weights_as_FeatureWeightsQuantizedFixed16();
      const auto fb_codebook = CreateVectorFromVector(weights.codebook(), &fbb);
      const auto fb_indices =
          CreateVectorFromVector(weights.weight_indices(), &fbb);
      return CreateFeatureWeightsQuantizedFixed16(fbb, fb_codebook, fb_indices)
          .Union();
    }
    case FeatureWeightsData::NONE:
      return {0};
  }
}

flatbuffers::Offset<void> CopyFeatureWeightsData(
    const FeatureIndexerData& data, flatbuffers::FlatBufferBuilder* fbb) {
  CHECK(fbb != nullptr);
  return CopyFeatureWeightsData(data, *fbb);
}

flatbuffers::Offset<FeatureLookupCache> CopyFeatureLookupCache(
    const FeatureIndexerData& data, flatbuffers::FlatBufferBuilder& fbb) {
  const auto* cache = data.lookup_cache();
  if (cache == nullptr) return {0};
  const auto* entries = cache->entries();
  if (entries == nullptr) {
    return CreateFeatureLookupCache(fbb, /*entries=*/0,
                                    cache->hash_multiplier());
  }
  return SerializeLookupCache(
      absl::MakeConstSpan(
          reinterpret_cast<const FeatureLookupCacheEntry*>(entries->Data()),
          entries->size()),
      cache->hash_multiplier(), fbb);
}

absl::StatusOr<flatbuffers::Offset<FeatureLookupCache>> BuildFeatureLookupCache(
    const absl::flat_hash_map<std::uint32_t, IndexedFloatFeature::IndexType>&
        dic,
    absl::Span<const std::uint32_t> feature_counts,
    absl::Span<const std::uint32_t> sorted_keys,
    const FeatureLookupCacheOptions& options,
    flatbuffers::FlatBufferBuilder& fbb) {
  RET_CHECK(absl::c_is_sorted(sorted_keys));
  ABSL_RETURN_IF_ERROR(ValidateLookupCacheOptions(options));
  if (options.max_entries == 0 || feature_counts.empty()) {
    return flatbuffers::Offset<FeatureLookupCache>{0};
  }
  RET_CHECK_EQ(feature_counts.size(), dic.size());

  const std::size_t num_buckets = absl::bit_floor(options.max_entries / 2);
  const std::uint8_t shift =
      static_cast<std::uint8_t>(32 - absl::countr_zero(num_buckets));

  std::vector<TwoWayBucket> buckets(num_buckets);
  bool any_populated = false;
  for (const auto& [fp, idx] : dic) {
    RET_CHECK_LT(idx, feature_counts.size());
    const std::uint32_t count = feature_counts[idx];
    if (fp == 0 || count == 0) continue;
    any_populated = true;
    buckets[BucketIndex(fp, options.hash_multiplier, shift)].Offer(fp, count);
  }
  if (!any_populated) {
    return flatbuffers::Offset<FeatureLookupCache>{0};
  }

  std::vector<FeatureLookupCacheEntry> entries(buckets.size() * 2);
  for (std::size_t b = 0; b < buckets.size(); ++b) {
    for (std::size_t slot = 0; slot < 2; ++slot) {
      const std::uint32_t fp = buckets[b].fp[slot];
      entries[b * 2 + slot] =
          fp == 0 ? FeatureLookupCacheEntry(0, 0)
                  : FeatureLookupCacheEntry(
                        fp, LookupInSortedKeys(sorted_keys, fp));
    }
  }
  return SerializeLookupCache(entries, options.hash_multiplier, fbb);
}

absl::StatusOr<flatbuffers::Offset<FeatureLookupCache>> RemapFeatureLookupCache(
    const FeatureLookupCache& old_cache,
    absl::Span<const std::uint32_t> sorted_keys,
    flatbuffers::FlatBufferBuilder& fbb) {
  RET_CHECK(absl::c_is_sorted(sorted_keys));
  ABSL_ASSIGN_OR_RETURN(const std::size_t num_buckets,
                        ValidateLookupCacheHeader(old_cache));
  const auto* old_entries = old_cache.entries();
  const std::size_t num_entries = num_buckets * 2;

  std::vector<FeatureLookupCacheEntry> new_entries(num_entries);
  for (std::size_t i = 0; i < num_entries; ++i) {
    const std::uint32_t fp = old_entries->Get(i)->fingerprint();
    new_entries[i] = fp == 0 ? FeatureLookupCacheEntry(0, 0)
                             : FeatureLookupCacheEntry(
                                   fp, LookupInSortedKeys(sorted_keys, fp));
  }
  return SerializeLookupCache(new_entries, old_cache.hash_multiplier(), fbb);
}

// Copies the given `FeatureIndexerData` to the given `FlatBufferBuilder`.
flatbuffers::Offset<FeatureIndexerData> CopyFeatureIndexerData(
    const FeatureIndexerData& data, flatbuffers::FlatBufferBuilder& fbb) {
  const auto fb_keys = CopyFeatureKeysData(data, fbb);
  const auto fb_weights = CopyFeatureWeightsData(data, fbb);
  const auto fb_cache = CopyFeatureLookupCache(data, fbb);
  return CreateFeatureIndexerData(fbb, fb_keys, data.weights_type(), fb_weights,
                                  data.hash_fn(), fb_cache);
}

flatbuffers::Offset<FeatureIndexerData> CopyFeatureIndexerData(
    const FeatureIndexerData& data, flatbuffers::FlatBufferBuilder* fbb) {
  CHECK(fbb != nullptr);
  return CopyFeatureIndexerData(data, *fbb);
}

absl::StatusOr<flatbuffers::Offset<FeatureIndexerData>>
BuildFeatureIndexerDataFromVectors(
    const std::vector<uint32_t>& keys, const FloatFeatureWeightVector& weights,
    FeatureIndexerHashFunction hash_fn, flatbuffers::FlatBufferBuilder& fbb,
    flatbuffers::Offset<FeatureLookupCache> lookup_cache) {
  const auto fb_keys = BuildFeatureKeysData(keys, fbb);
  const auto fb_weights =
      CreateFeatureWeightsFloats(fbb, fbb.CreateVector(weights)).Union();
  return CreateFeatureIndexerData(fbb, fb_keys,
                                  FeatureWeightsData::FeatureWeightsFloats,
                                  fb_weights, hash_fn, lookup_cache);
}

absl::StatusOr<flatbuffers::Offset<FeatureIndexerData>>
BuildFeatureIndexerDataFromVectors(
    const std::vector<uint32_t>& keys, const FloatFeatureWeightVector& weights,
    FeatureIndexerHashFunction hash_fn, flatbuffers::FlatBufferBuilder* fbb,
    flatbuffers::Offset<FeatureLookupCache> lookup_cache) {
  RET_CHECK_NE(fbb, nullptr);
  return BuildFeatureIndexerDataFromVectors(keys, weights, hash_fn, *fbb,
                                            lookup_cache);
}

absl::Status LoadFeatureIndexerData(
    const FeatureIndexerData* feature_indexer_data,
    absl::flat_hash_map<std::uint32_t, IndexedFloatFeature::IndexType>& dic,
    FloatFeatureWeightVector& weight_vector,
    FeatureIndexerHashFunction& hash_fn) {
  dic.clear();
  weight_vector.clear();
  RET_CHECK_NE(feature_indexer_data, nullptr);

  hash_fn = feature_indexer_data->hash_fn();

  const auto* keys_data = feature_indexer_data->keys();
  if (keys_data == nullptr) return absl::OkStatus();

  ABSL_ASSIGN_OR_RETURN(
      auto decoder,
      elias_fano::ForwardDecoder::Make(absl::MakeSpan(
          reinterpret_cast<const char*>(feature_indexer_data->keys()->data()),
          feature_indexer_data->keys()->size())));
  const std::size_t num_keys = decoder.size();
  dic.reserve(num_keys);

  while (!decoder.done()) {
    const bool inserted = dic.emplace(decoder.value(), decoder.index()).second;
    RET_CHECK(inserted) << "Duplicate key in FeatureIndexerData: "
                        << decoder.value();
    decoder.Next();
  }
  auto fi = FeatureIndexer::New(feature_indexer_data);
  ABSL_RETURN_IF_ERROR(fi->status());
  ABSL_RETURN_IF_ERROR(fi->ExportWeights(&weight_vector));
  RET_CHECK_EQ(dic.size(), weight_vector.size());
  return absl::OkStatus();
}

}  // namespace subako_nlp
