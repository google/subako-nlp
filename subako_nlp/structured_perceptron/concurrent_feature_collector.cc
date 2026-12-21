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

#include "subako_nlp/structured_perceptron/concurrent_feature_collector.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_builder.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "gloop/strings/numbers.h"
#include "subako_nlp/structured_perceptron/feature.h"
#include "subako_nlp/structured_perceptron/feature_indexer.lite.fbs.h"
#include "subako_nlp/structured_perceptron/feature_indexer_build.h"
#include "subako_nlp/structured_perceptron/mutable_feature_indexer.h"
#include "subako_nlp/structured_perceptron/mutable_feature_weights.h"

namespace subako_nlp {

ConcurrentFeatureCollector::WorkerSet*
ConcurrentFeatureCollector::RegisterWorker() const {
  auto worker_set = std::make_unique<WorkerSet>();
  WorkerSet* ptr = worker_set.get();
  {
    absl::MutexLock lock(mutex_);
    worker_sets_.push_back(std::move(worker_set));
  }
  return ptr;
}

void ConcurrentFeatureCollector::ResetDicCounts(std::size_t size) {
  if (size == 0) {
    dic_counts_.reset();
    return;
  }
  dic_counts_ = std::make_unique<std::atomic<std::uint32_t>[]>(size);
}

std::size_t ConcurrentFeatureCollector::ApproximateSize() const {
  absl::MutexLock lock(mutex_);
  std::size_t seen_count = 0;
  for (const auto& ws : worker_sets_) {
    seen_count += ws->approx_size.load(std::memory_order_relaxed);
  }
  return dic_.size() + seen_count;
}

void ConcurrentFeatureCollector::MergeWorkers() {
  const std::size_t initial_dic_size = dic_.size();
  if (feature_counts_.size() < initial_dic_size) {
    feature_counts_.resize(initial_dic_size, 0);
  }

  std::size_t total_seen = 0;
  for (auto& ws : worker_sets_) {
    total_seen += ws->counts.size();
    if (initial_dic_size > 0) {
      for (const DicCacheSlot& slot : ws->dic_cache) {
        if (slot.count > 0) {
          AddSaturated(feature_counts_[slot.id], slot.count);
        }
      }
    }
  }
  if (dic_counts_ != nullptr) {
    for (std::size_t i = 0; i < initial_dic_size; ++i) {
      AddSaturated(feature_counts_[i],
                   dic_counts_[i].load(std::memory_order_relaxed));
    }
    dic_counts_.reset();
  }

  std::vector<std::pair<std::uint32_t, std::uint32_t>> fp_counts;
  fp_counts.reserve(total_seen);
  for (auto& ws : worker_sets_) {
    for (const auto& [fp, count] : ws->counts) {
      fp_counts.emplace_back(fp, count);
    }
    ws->counts = {};
  }
  worker_sets_.clear();

  if (fp_counts.empty()) return;

  absl::c_sort(fp_counts,
               [](const auto& a, const auto& b) { return a.first < b.first; });

  std::size_t write = 0;
  for (std::size_t read = 1; read < fp_counts.size(); ++read) {
    if (fp_counts[read].first == fp_counts[write].first) {
      AddSaturated(fp_counts[write].second, fp_counts[read].second);
    } else {
      fp_counts[++write] = fp_counts[read];
    }
  }
  fp_counts.resize(write + 1);

  if (!dic_.empty()) {
    LOG(INFO) << "ConcurrentFeatureCollector started with "
              << strings::SimpleItoaWithCommas(dic_.size())
              << " features, collected "
              << strings::SimpleItoaWithCommas(fp_counts.size())
              << " new features";
  }

  dic_.reserve(dic_.size() + fp_counts.size());
  feature_counts_.reserve(dic_.size() + fp_counts.size());
  for (const auto& [fp, count] : fp_counts) {
    const auto id = static_cast<IndexedFloatFeature::IndexType>(dic_.size());
    dic_.emplace(fp, id);
    feature_counts_.push_back(count);
  }
  weight_vector_.resize(dic_.size());
}

void ConcurrentFeatureCollector::Flush() {
  absl::MutexLock lock(mutex_);
  DCHECK(!is_populated_.load(std::memory_order_acquire))
      << "Flush called after PopulateFromSeen";
  if (is_populated_.load(std::memory_order_acquire)) return;
  MergeWorkers();
  ResetDicCounts(dic_.size());
  collector_id_.store(
      next_collector_id_.fetch_add(1, std::memory_order_relaxed),
      std::memory_order_relaxed);
}

void ConcurrentFeatureCollector::PopulateFromSeen() {
  absl::MutexLock lock(mutex_);
  if (is_populated_.load(std::memory_order_acquire)) return;
  is_populated_.store(true, std::memory_order_release);
  MergeWorkers();
}

absl::StatusOr<std::unique_ptr<MutableFeatureIndexer>>
ConcurrentFeatureCollector::ToMutableFeatureIndexer() && {
  ABSL_RETURN_IF_ERROR(status_);
  PopulateFromSeen();
  feature_counts_.clear();
  return MutableFeatureIndexer::Make(std::move(dic_), std::move(weight_vector_),
                                     hash_fn_);
}

absl::StatusOr<std::unique_ptr<MutableFeatureWeights>>
ConcurrentFeatureCollector::ToMutableFeatureWeights() && {
  ABSL_RETURN_IF_ERROR(status_);
  PopulateFromSeen();
  return MutableFeatureWeights::Make(std::move(dic_), std::move(weight_vector_),
                                     hash_fn_, std::move(feature_counts_));
}

absl::Status ConcurrentFeatureCollector::Load(
    const FeatureIndexerData* feature_indexer_data) {
  absl::Status status = LoadFeatureIndexerData(feature_indexer_data, dic_,
                                               weight_vector_, hash_fn_);
  if (status.ok() && dic_.size() != weight_vector_.size()) {
    status = absl::StatusBuilder(absl::StatusCode::kInvalidArgument)
             << "dic.size() != weight_vector.size() (" << dic_.size()
             << " != " << weight_vector_.size() << ")";
  }
  if (!status.ok()) {
    dic_.clear();
    weight_vector_.clear();
    feature_counts_.clear();
    dic_counts_.reset();
    return status;
  }
  feature_counts_.assign(dic_.size(), 0);
  ResetDicCounts(dic_.size());
  return absl::OkStatus();
}

}  // namespace subako_nlp
