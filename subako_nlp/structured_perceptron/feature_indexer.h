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

#ifndef SUBAKO_NLP_STRUCTURED_PERCEPTRON_FEATURE_INDEXER_H_
#define SUBAKO_NLP_STRUCTURED_PERCEPTRON_FEATURE_INDEXER_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "absl/base/optimization.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "gloop/util/coding/elias_fano/coding.h"
#include "gloop/util/hash/farmhash.h"
#include "subako_nlp/structured_perceptron/feature.h"
#include "subako_nlp/structured_perceptron/feature_indexer.lite.fbs.h"
#include "xxhash.h"

namespace subako_nlp {

// Maximum number of 2-slot buckets accepted when loading or remapping a
// `FeatureLookupCache` (2^26 buckets = 2^27 entries = 1 GiB).
inline constexpr std::size_t kMaxLookupCacheBuckets = std::size_t{1} << 26;

// Validates the structural header of `lookup_cache` (non-null entries,
// non-zero `hash_multiplier`, even entry count with power-of-two bucket count
// in `[1, kMaxLookupCacheBuckets]`) and returns `num_buckets`.
absl::StatusOr<std::size_t> ValidateLookupCacheHeader(
    const FeatureLookupCache& lookup_cache);

inline uint32_t FingerprintXxHash32(absl::string_view data) {
  return XXH32(data.data(), data.size(), /*seed=*/0);
}

inline uint32_t FingerprintXxHash3_32(absl::string_view data) {
  return static_cast<uint32_t>(XXH3_64bits(data.data(), data.size()));
}

inline uint32_t Fingerprint32(FeatureIndexerHashFunction hash_fn,
                              absl::string_view s) {
  switch (hash_fn) {
    case FeatureIndexerHashFunction::FARMHASH32:
      return farmhash::farmhashmk::Hash32(s.data(), s.size());
    case FeatureIndexerHashFunction::XXHASH32:
      return FingerprintXxHash32(s);
    case FeatureIndexerHashFunction::XXHASH3_32:
      return FingerprintXxHash3_32(s);
  }
}

// This class is used to aggregate multiple fingerprints into a single one.
//
// The fingerprints produced do not change (as the underlying fingerprint method
// does not change). The fingerprints are not homomorphic, i.e.,
// Mixer(Fingerprint(a), Fingerprint(b)) != Fingerprint(StrCat(a, b)).
class Fingerprint32Mixer {
 public:
  explicit Fingerprint32Mixer(FeatureIndexerHashFunction hash_fn)
      : hash_fn_(hash_fn) {}

  // Adds a new value to mix into the generated fingerprint. This can be called
  // as many times as needed.
  void Add(std::uint32_t value) {
    if (size_ == buffer_.size()) {
      buffer_[0] = Value();
      size_ = 1;
    }
    buffer_[size_] = value;
    ++size_;
  }

  // Returns the fingerprint of the currently provided constituent
  // fingerprints. This can be called while adding further fingerprints with
  // Add() freely.
  std::uint32_t Value() const {
    auto begin = reinterpret_cast<const char*>(buffer_.data());
    absl::string_view buffer_string(begin, size_ * sizeof(std::uint32_t));
    return Fingerprint32(hash_fn_, buffer_string);
  }

 private:
  FeatureIndexerHashFunction hash_fn_;
  std::array<std::uint32_t, 32> buffer_;
  std::size_t size_ = 0;
};

// Base feature indexer interface.
// Has 2 implementations, `FeatureIndexer` and `MutableFeatureIndexer`.
class BaseFeatureIndexer {
 public:
  explicit BaseFeatureIndexer(FeatureIndexerHashFunction hash_fn)
      : hash_fn_(hash_fn) {}

  virtual ~BaseFeatureIndexer() = default;

  // Current status.
  virtual absl::Status status() const = 0;

  // Runs full linear payload validation (e.g. `elias_fano::Validate()` on
  // encoded keys for immutable indexers).
  virtual absl::Status Validate() const { return status(); }

  // Feature index from feature key.
  IndexedFloatFeature::IndexType id(absl::string_view key) const {
    return idFromFingerprint(Fingerprint(hash_fn_, key));
  }

  // Feature index from fingerprint.
  virtual IndexedFloatFeature::IndexType idFromFingerprint(
      IndexedFloatFeature::IndexType fp) const = 0;

  // Number of features.
  virtual std::size_t size() const = 0;

  // Returns the dot product with `fv`.
  virtual float Dot(absl::Span<const IndexedFloatFeature> fv) const = 0;
  float Dot(const IndexedFloatFeatureVector& fv) const {
    return Dot(absl::MakeConstSpan(fv));
  }

  // Returns the weight of a known individual feature
  // for debugging and testing purposes.
  virtual float GetWeight(IndexedFloatFeature::IndexType index) const = 0;

  // Returns the score of an individual feature for debugging purposes.
  float Score(IndexedFloatFeature::IndexType index, float value) const {
    return GetWeight(index) * value;
  }

  // Turns a string into a fingerprint which is used for id generation.
  static IndexedFloatFeature::IndexType Fingerprint(
      FeatureIndexerHashFunction hash_fn, absl::string_view key) {
    return static_cast<IndexedFloatFeature::IndexType>(
        Fingerprint32(hash_fn, key));
  }

  FeatureIndexerHashFunction hash_fn() const { return hash_fn_; }

 protected:
  FeatureIndexerHashFunction hash_fn_;
};

// Immutable feature indexer backed by a `FeatureIndexerData` flatbuffer.
class FeatureIndexer : public BaseFeatureIndexer {
 public:
  // Runs O(1) structural checks (including requiring the Elias-Fano `ZEROS`
  // skip index when `bits() > kMaxBitsNoIndex`, plus lookup cache validation
  // when present) without scanning Elias-Fano keys, float weights, or quantized
  // codebooks/indices. Callers must check `status()`, and call `Validate()`
  // before using on untrusted inputs. `feature_indexer_data` must not be freed
  // until the destructor is called.
  static std::unique_ptr<FeatureIndexer> New(
      const FeatureIndexerData* feature_indexer_data);
  ~FeatureIndexer() override = default;

  std::size_t size() const final {
    return status_.ok() && decoder_.has_value() ? decoder_->size() : 0;
  }

  // Returns the dot product with `fv`.
  float Dot(absl::Span<const IndexedFloatFeature> fv) const final;
  using BaseFeatureIndexer::Dot;

  // Returns the weight of a known individual feature
  // for debugging and testing purposes.
  float GetWeight(IndexedFloatFeature::IndexType index) const final;

  // Exports the internal weights as `weight_vector`.
  // Quantized weight vector is converted into the original weight.
  absl::Status ExportWeights(FloatFeatureWeightVector* weight_vector) const;

  // Returns true if the weights are quantized.
  bool IsQuantized() const;

  absl::Status status() const final { return status_; }

  // Thoroughly validates the Elias-Fano keys payload via
  // `elias_fano::Validate()`, verifies that float weights or quantized codebook
  // entries are finite, and verifies quantized weight indices against
  // smaller-than-max codebooks (in addition to the O(1) structural checks run
  // during `Load()`).
  //
  // Complexity: O(keys.size()) time plus O(num_keys) for float weights or
  // partial codebooks and O(codebook.size()) for quantized codebooks; O(1)
  // extra space.
  absl::Status Validate() const final;
  // Returns the number of weights in the given indexer data.
  static std::size_t GetNumWeights(const FeatureIndexerData& fi_data);

  // The total in-memory size and the sizes of individual parts.
  std::string SizeDebugString() const;

  // Returns the number of slots in the static lookup cache, or 0 if absent.
  std::size_t lookup_cache_size() const;

 protected:
  explicit FeatureIndexer(const FeatureIndexerData* feature_indexer_data)
      : BaseFeatureIndexer(feature_indexer_data != nullptr
                               ? feature_indexer_data->hash_fn()
                               : FeatureIndexerHashFunction::FARMHASH32),
        status_(Load(feature_indexer_data)) {}

  const FeatureIndexerData* feature_indexer_data() const {
    return feature_indexer_data_;
  }

  IndexedFloatFeature::IndexType LookupDecoder(
      IndexedFloatFeature::IndexType fp) const {
    if (ABSL_PREDICT_FALSE(decoder_->size() == 0)) {
      return IndexedFloatFeature::kInvalidIndex;
    }
    const std::size_t idx = decoder_->Find(fp);
    return idx < decoder_->size()
               ? static_cast<IndexedFloatFeature::IndexType>(idx)
               : IndexedFloatFeature::kInvalidIndex;
  }

  std::optional<elias_fano::Decoder> decoder_;

 private:
  absl::Status Load(const FeatureIndexerData* feature_indexer_data);

  const FeatureIndexerData* feature_indexer_data_ = nullptr;

  absl::Status status_;
};

// A fixed size array of feature indexers.
class FeatureIndexersArray {
 public:
  // Makes N feature indexers from the given size and generator function.
  // Does not own `FeatureIndexerData` which must outlive the `FeatureIndexer`s.
  // Runs the same load-time checks as `FeatureIndexer::New()`; call
  // `Validate()` on each element before using on untrusted inputs.
  //
  // NB: If `n == 0`, returns `nullptr`.
  static absl::StatusOr<std::unique_ptr<FeatureIndexersArray>> Make(
      std::size_t n,
      absl::FunctionRef<const FeatureIndexerData*(std::size_t)> gen);

  virtual ~FeatureIndexersArray() = default;

  virtual const FeatureIndexer& operator[](std::size_t i) const = 0;
};

}  // namespace subako_nlp
#endif  // SUBAKO_NLP_STRUCTURED_PERCEPTRON_FEATURE_INDEXER_H_
