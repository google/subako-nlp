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

#ifndef SUBAKO_NLP_STRUCTURED_PERCEPTRON_CONCURRENT_FEATURE_COLLECTOR_H_
#define SUBAKO_NLP_STRUCTURED_PERCEPTRON_CONCURRENT_FEATURE_COLLECTOR_H_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "absl/base/optimization.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_builder.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "subako_nlp/structured_perceptron/feature.h"
#include "subako_nlp/structured_perceptron/feature_indexer.h"
#include "subako_nlp/structured_perceptron/feature_indexer.lite.fbs.h"
#include "subako_nlp/structured_perceptron/mutable_feature_indexer.h"
#include "subako_nlp/structured_perceptron/mutable_feature_weights.h"

namespace subako_nlp {

// Thread-safe feature collector, used during training.
//
// This feature indexer only collects the seen feature fingerprints.
// It does not hold weights and always returns 0 from `id`.
//
// NOTE: Thread-local caching is optimized for sequential phases. A worker
// thread must not interleave calls to idFromFingerprint() between multiple
// concurrent collector instances, as this triggers re-registration on every
// call. All worker threads calling idFromFingerprint() must complete and join
// before ToMutableFeatureIndexer() or ToMutableFeatureWeights() is called.
class ConcurrentFeatureCollector : public BaseFeatureIndexer {
 public:
  explicit ConcurrentFeatureCollector(FeatureIndexerHashFunction hash_fn)
      : BaseFeatureIndexer(hash_fn), status_(absl::OkStatus()) {}
  explicit ConcurrentFeatureCollector(
      const FeatureIndexerData* feature_indexer_data)
      : BaseFeatureIndexer(feature_indexer_data != nullptr
                               ? feature_indexer_data->hash_fn()
                               : FeatureIndexerHashFunction::FARMHASH32),
        status_(Load(feature_indexer_data)) {}

  explicit ConcurrentFeatureCollector(MutableFeatureIndexer&& fi)
      : BaseFeatureIndexer(fi.hash_fn_),
        dic_(std::move(fi.dic_)),
        weight_vector_(std::move(fi.weight_vector_)) {
    if (dic_.size() != weight_vector_.size()) {
      status_ = absl::StatusBuilder(absl::StatusCode::kInvalidArgument)
                << "dic.size() != weight_vector.size() (" << dic_.size()
                << " != " << weight_vector_.size() << ")";
    } else {
      status_ = absl::OkStatus();
    }
  }

  // NOTE: Always returns 0.
  //
  // This method is only used for collecting the keys.
  // The IDs are populated in ToMutableFeatureIndexer() or
  // ToMutableFeatureWeights().
  IndexedFloatFeature::IndexType idFromFingerprint(
      IndexedFloatFeature::IndexType fp) const final {
    DCHECK(!is_populated_.load(std::memory_order_acquire))
        << "idFromFingerprint called after PopulateFromSeen";
    if (ABSL_PREDICT_FALSE(is_populated_.load(std::memory_order_acquire))) {
      return 0;
    }
    if (dic_.contains(fp)) return 0;

    static thread_local ThreadRegistration tls_reg;
    if (ABSL_PREDICT_FALSE(tls_reg.collector_id != collector_id_)) {
      tls_reg.worker_set = RegisterWorker();
      tls_reg.collector_id = collector_id_;
    }
    if (tls_reg.worker_set->seen.insert(fp).second) {
      tls_reg.worker_set->approx_size.store(tls_reg.worker_set->seen.size(),
                                            std::memory_order_relaxed);
    }
    return 0;
  }

  std::size_t ApproximateSize() const;

  absl::StatusOr<std::unique_ptr<MutableFeatureIndexer>>
  ToMutableFeatureIndexer() &&;
  absl::StatusOr<std::unique_ptr<MutableFeatureWeights>>
  ToMutableFeatureWeights() &&;

  std::size_t size() const final {
    LOG(FATAL) << "Not supported";
    return 0;
  }

  float Dot(absl::Span<const IndexedFloatFeature> fv) const final {
    LOG(FATAL) << "Not supported";
    return 0;
  }
  using BaseFeatureIndexer::Dot;

  float GetWeight(IndexedFloatFeature::IndexType index) const final {
    LOG(FATAL) << "Not supported";
    return 0;
  }

  absl::Status status() const final { return status_; }

 private:
  struct WorkerSet {
    absl::flat_hash_set<std::uint32_t> seen;
    std::atomic<std::size_t> approx_size{0};
  };

  struct ThreadRegistration {
    std::uint64_t collector_id = 0;
    WorkerSet* worker_set = nullptr;
  };

  WorkerSet* RegisterWorker() const;
  absl::Status Load(const FeatureIndexerData* feature_indexer_data);
  void PopulateFromSeen();

  static inline std::atomic<std::uint64_t> next_collector_id_{1};
  const std::uint64_t collector_id_ =
      next_collector_id_.fetch_add(1, std::memory_order_relaxed);

  mutable absl::Mutex mutex_;
  mutable std::vector<std::unique_ptr<WorkerSet>> worker_sets_
      ABSL_GUARDED_BY(mutex_);

  absl::flat_hash_map<std::uint32_t, IndexedFloatFeature::IndexType> dic_;
  FloatFeatureWeightVector weight_vector_;

  std::atomic<bool> is_populated_{false};
  absl::Status status_;
};

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_STRUCTURED_PERCEPTRON_CONCURRENT_FEATURE_COLLECTOR_H_
