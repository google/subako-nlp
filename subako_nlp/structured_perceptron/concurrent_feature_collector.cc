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

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "gloop/strings/numbers.h"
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

std::size_t ConcurrentFeatureCollector::ApproximateSize() const {
  absl::MutexLock lock(mutex_);
  std::size_t seen_count = 0;
  for (const auto& ws : worker_sets_) {
    seen_count += ws->approx_size.load(std::memory_order_relaxed);
  }
  return dic_.size() + seen_count;
}

void ConcurrentFeatureCollector::PopulateFromSeen() {
  absl::MutexLock lock(mutex_);
  if (is_populated_.load(std::memory_order_acquire)) return;
  std::size_t total_seen = 0;
  for (const auto& ws : worker_sets_) {
    total_seen += ws->seen.size();
  }

  std::vector<std::uint32_t> fps;
  fps.reserve(total_seen);
  for (auto& ws : worker_sets_) {
    fps.insert(fps.end(), ws->seen.begin(), ws->seen.end());
    ws->seen.clear();
  }
  worker_sets_.clear();

  absl::c_sort(fps);
  fps.erase(std::unique(fps.begin(), fps.end()), fps.end());

  if (!dic_.empty()) {
    LOG(INFO) << "ConcurrentFeatureCollector started with "
              << strings::SimpleItoaWithCommas(dic_.size())
              << " features, collected "
              << strings::SimpleItoaWithCommas(fps.size()) << " new features";
  }

  dic_.reserve(dic_.size() + fps.size());
  for (const auto fp : fps) dic_.emplace(fp, dic_.size());
  weight_vector_.resize(dic_.size());
  is_populated_.store(true, std::memory_order_release);
}

absl::StatusOr<std::unique_ptr<MutableFeatureIndexer>>
ConcurrentFeatureCollector::ToMutableFeatureIndexer() && {
  ABSL_RETURN_IF_ERROR(status_);
  PopulateFromSeen();
  return MutableFeatureIndexer::Make(std::move(dic_), std::move(weight_vector_),
                                     hash_fn_);
}

absl::StatusOr<std::unique_ptr<MutableFeatureWeights>>
ConcurrentFeatureCollector::ToMutableFeatureWeights() && {
  ABSL_RETURN_IF_ERROR(status_);
  PopulateFromSeen();
  return MutableFeatureWeights::Make(std::move(dic_), std::move(weight_vector_),
                                     hash_fn_);
}

absl::Status ConcurrentFeatureCollector::Load(
    const FeatureIndexerData* feature_indexer_data) {
  return LoadFeatureIndexerData(feature_indexer_data, dic_, weight_vector_,
                                hash_fn_);
}

}  // namespace subako_nlp
