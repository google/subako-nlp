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

#ifndef SUBAKO_NLP_STRUCTURED_PERCEPTRON_TRAINER_PRUNE_WEIGHTS_H_
#define SUBAKO_NLP_STRUCTURED_PERCEPTRON_TRAINER_PRUNE_WEIGHTS_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <queue>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "gloop/util/status/ret_check.h"

namespace subako_nlp {

namespace prune_weights_internal {

// Finds the minimum weight that is smaller than `ratio` of all elements in
// weights.
template <typename Weights>
float FindThreshold(float ratio, const Weights& weights) {
  if (weights.empty()) return 0.0f;
  const std::size_t k = (1.0 - ratio) * weights.size();

  if (k == 0) {
    // If k is 0, we want to keep 0 elements. Weights are kept if
    // std::fabs(w) > threshold. To keep 0 elements, the threshold must be
    // greater than or equal to all std::fabs(w). Thus, we return the maximum
    // absolute weight.
    float max_abs_w = 0.0f;
    for (const float w : weights) {
      max_abs_w = std::max(max_abs_w, std::fabs(w));
    }
    return max_abs_w;
  }

  // Max-heap to keep track of the k smallest values.
  std::priority_queue<float> pq;
  for (const float w : weights) {
    const float abs_w = std::fabs(w);
    if (pq.size() < k) {
      pq.push(abs_w);
    } else if (abs_w < pq.top()) {
      // If pq has k elements, and the current abs_w is smaller than the largest
      // of the k smallest elements seen so far (pq.top()).
      pq.pop();
      pq.push(abs_w);
    }
  }
  return pq.top();
}

}  // namespace prune_weights_internal

template <typename Weights, typename KeyFn, typename NextKeyFn>
absl::Status PruneWeights(float prune_ratio, const Weights& weights,
                          KeyFn&& key_fn, NextKeyFn&& next_key_fn,
                          std::vector<uint32_t>& out_keys,
                          std::vector<float>& out_weights) {
  RET_CHECK_GT(prune_ratio, 0.0f);
  const float keep_ratio = 1.0f - prune_ratio;
  const float threshold =
      prune_weights_internal::FindThreshold(keep_ratio, weights);
  const size_t to_keep = absl::c_count_if(
      weights, [threshold](float w) { return std::fabs(w) >= threshold; });
  LOG(INFO) << "Keeping " << keep_ratio * 100 << "% of " << weights.size()
            << " weights (|w| ≤ " << threshold << ")";
  out_keys.reserve(to_keep);
  out_weights.reserve(to_keep);
  for (const float w : weights) {
    if (std::fabs(w) <= threshold) {
      next_key_fn();
      continue;
    }
    out_keys.push_back(key_fn());
    out_weights.push_back(w);
    next_key_fn();
  }
  LOG(INFO) << "Pruned " << (weights.size() - out_keys.size()) << " weights.\n"
            << "Kept " << out_keys.size() << " of " << weights.size()
            << " weights";
  return absl::OkStatus();
}

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_STRUCTURED_PERCEPTRON_TRAINER_PRUNE_WEIGHTS_H_
