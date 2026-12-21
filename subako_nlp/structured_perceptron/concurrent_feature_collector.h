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

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "absl/base/optimization.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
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
// Collects seen feature fingerprints and their saturating `uint32_t` lookup
// frequencies (when `set_count_frequencies(true)` is active, the default)
// across worker threads. It does not hold active weights for inference and
// always returns 0 from `id`.
//
// NOTE: Thread-local caching is optimized for sequential phases. A worker
// thread must not interleave calls to `idFromFingerprint()` between multiple
// concurrent collector instances, as this triggers re-registration on every
// call. All worker threads calling `idFromFingerprint()` must complete and join
// before `Flush()`, `set_count_frequencies()`, `ToMutableFeatureIndexer()`, or
// `ToMutableFeatureWeights()` is called.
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
      dic_.clear();
      weight_vector_.clear();
    } else {
      feature_counts_.assign(dic_.size(), 0);
      ResetDicCounts(dic_.size());
      status_ = absl::OkStatus();
    }
  }

  // Controls whether subsequent `idFromFingerprint()` calls increment lookup
  // counts. When false, unseen fingerprints are still collected with count 0
  // while pre-existing `dic_` hits are not counted. Must only be called
  // between parallel phases when no workers are calling `idFromFingerprint()`.
  void set_count_frequencies(bool count_frequencies) {
    count_frequencies_ = count_frequencies;
  }

  // NOTE: Always returns 0.
  //
  // Collects feature fingerprints and (when enabled) lookup frequencies.
  // Feature IDs and aggregated counts are materialized by `Flush()`,
  // `ToMutableFeatureIndexer()`, or `ToMutableFeatureWeights()`.
  IndexedFloatFeature::IndexType idFromFingerprint(
      IndexedFloatFeature::IndexType fp) const final {
    DCHECK(!is_populated_.load(std::memory_order_acquire))
        << "idFromFingerprint called after PopulateFromSeen";
    if (ABSL_PREDICT_FALSE(is_populated_.load(std::memory_order_acquire))) {
      return 0;
    }

    static thread_local ThreadRegistration tls_reg;
    const std::uint64_t cid = collector_id_.load(std::memory_order_relaxed);
    if (ABSL_PREDICT_FALSE(tls_reg.collector_id != cid)) {
      tls_reg.worker_set = RegisterWorker();
      tls_reg.collector_id = cid;
    }
    WorkerSet& ws = *tls_reg.worker_set;

    if (!dic_.empty()) {
      if (const auto it = dic_.find(fp); it != dic_.end()) {
        if (count_frequencies_) {
          const std::uint32_t id = it->second;
          DicCacheSlot& slot = ws.dic_cache[id & (kDicCacheSize - 1)];
          if (slot.count > 0 && slot.id == id) {
            if (slot.count < kMaxCount) ++slot.count;
          } else {
            if (slot.count > 0) {
              AtomicAddSaturated(dic_counts_[slot.id], slot.count);
            }
            slot.id = id;
            slot.count = 1;
          }
        }
        return 0;
      }
    }

    const auto [it, inserted] =
        ws.counts.try_emplace(fp, count_frequencies_ ? 1u : 0u);
    if (inserted) {
      ws.approx_size.store(ws.counts.size(), std::memory_order_relaxed);
    } else if (count_frequencies_ && it->second < kMaxCount) {
      ++it->second;
    }
    return 0;
  }

  // Merges all per-worker collected fingerprints and counts into `dic_`,
  // `weight_vector_`, and `feature_counts_`, resets the shared `dic_counts_`
  // table for the new `dic_.size()`, and bumps the registration epoch so
  // subsequent phases re-register clean worker sets.
  //
  // Useful after a single-threaded warm-up phase so subsequent parallel
  // workers hit the read-only `dic_` without duplicating warm-up keys in their
  // per-worker maps while preserving warm-up counts.
  //
  // Must only be called when no worker threads are calling `idFromFingerprint`.
  void Flush();

  std::size_t ApproximateSize() const;

  // Finalizes collection into a `MutableFeatureIndexer` (discards collected
  // lookup frequency counts).
  absl::StatusOr<std::unique_ptr<MutableFeatureIndexer>>
  ToMutableFeatureIndexer() &&;

  // Finalizes collection into a `MutableFeatureWeights`, forwarding aggregated
  // lookup frequency counts for static lookup cache construction.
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
  static constexpr std::uint32_t kMaxCount =
      std::numeric_limits<std::uint32_t>::max();
  static constexpr std::size_t kDicCacheSize = 4096;  // 32 KiB per worker.
  static_assert((kDicCacheSize & (kDicCacheSize - 1)) == 0);

  struct DicCacheSlot {
    std::uint32_t id = 0;
    std::uint32_t count = 0;
  };

  struct WorkerSet {
    absl::flat_hash_map<std::uint32_t, std::uint32_t> counts;
    std::array<DicCacheSlot, kDicCacheSize> dic_cache{};
    std::atomic<std::size_t> approx_size{0};
  };

  struct ThreadRegistration {
    std::uint64_t collector_id = 0;
    WorkerSet* worker_set = nullptr;
  };

  static void AddSaturated(std::uint32_t& dst, std::uint32_t delta) {
    dst = (kMaxCount - dst < delta) ? kMaxCount : (dst + delta);
  }

  static void AtomicAddSaturated(std::atomic<std::uint32_t>& dst,
                                 std::uint32_t delta) {
    std::uint32_t cur = dst.load(std::memory_order_relaxed);
    while (cur < kMaxCount) {
      const std::uint32_t next =
          (kMaxCount - cur < delta) ? kMaxCount : (cur + delta);
      if (dst.compare_exchange_weak(cur, next, std::memory_order_relaxed,
                                    std::memory_order_relaxed)) {
        return;
      }
    }
  }

  WorkerSet* RegisterWorker() const;
  absl::Status Load(const FeatureIndexerData* feature_indexer_data);
  void ResetDicCounts(std::size_t size);
  void MergeWorkers() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);
  void PopulateFromSeen();

  static inline std::atomic<std::uint64_t> next_collector_id_{1};
  std::atomic<std::uint64_t> collector_id_{
      next_collector_id_.fetch_add(1, std::memory_order_relaxed)};

  mutable absl::Mutex mutex_;
  mutable std::vector<std::unique_ptr<WorkerSet>> worker_sets_
      ABSL_GUARDED_BY(mutex_);

  absl::flat_hash_map<std::uint32_t, IndexedFloatFeature::IndexType> dic_;
  FloatFeatureWeightVector weight_vector_;
  std::vector<std::uint32_t> feature_counts_;
  mutable std::unique_ptr<std::atomic<std::uint32_t>[]> dic_counts_;
  bool count_frequencies_ = true;

  std::atomic<bool> is_populated_{false};
  absl::Status status_;
};

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_STRUCTURED_PERCEPTRON_CONCURRENT_FEATURE_COLLECTOR_H_
