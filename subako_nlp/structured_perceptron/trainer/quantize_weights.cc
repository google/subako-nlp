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

#include "subako_nlp/structured_perceptron/trainer/quantize_weights.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "gloop/util/status/ret_check.h"

namespace subako_nlp::quantization {

bool AbslParseFlag(absl::string_view text, QuantizationType* result,
                   std::string* error) {
  if (text == "fixed8") {
    *result = QuantizationType::FIXED8;
    return true;
  }
  if (text == "fixed16") {
    *result = QuantizationType::FIXED16;
    return true;
  }
  if (text.empty()) {
    *result = QuantizationType::NONE;
    return true;
  }
  *error = "unknown enum value";
  return false;
}

std::string AbslUnparseFlag(QuantizationType task_type) {
  switch (task_type) {
    case QuantizationType::FIXED16:
      return "fixed16";
    case QuantizationType::FIXED8:
      return "fixed8";
    case QuantizationType::NONE:
      return "";
  }
}

absl::Status Quantize(absl::Span<const float> weights, QuantizationType type,
                      std::vector<std::uint32_t>* index,
                      std::vector<float>* codebook) {
  RET_CHECK(type == QuantizationType::FIXED16 ||
            type == QuantizationType::FIXED8);
  RET_CHECK(index);
  RET_CHECK(codebook);

  if (weights.empty()) {
    index->clear();
    codebook->clear();
    LOG(INFO) << "Weights are empty, skipping quantization.";
    return absl::OkStatus();
  }

  int codebook_size = (type == QuantizationType::FIXED8) ? 1 << 8 : 1 << 16;
  const int batch_size = (type == QuantizationType::FIXED8) ? 1 << 2 : 1 << 8;

  auto dist = [](float c, float w) { return std::abs(c - w); };

  // Finds the closest codebook using binary search.
  auto encode = [&dist](absl::Span<const float> cb, float w) -> int {
    const auto r = std::lower_bound(cb.begin(), cb.end(), w);
    if (r == cb.end()) return cb.size() - 1;
    const int c = static_cast<std::size_t>(r - cb.begin());
    return (c > 0 && dist(cb[c - 1], w) < dist(cb[c], w)) ? c - 1 : c;
  };

  // Initializes codebooks with K-means++.
  // https://en.wikipedia.org/wiki/K-means%2B%2B
  std::vector<float> cb;
  {
    LOG(INFO) << "Initializing code book with Kmeans++.";
    std::vector<float> w(weights.begin(), weights.end());
    std::sort(w.begin(), w.end());

    // The codebook can be smaller than `codebook_size` if there aren't
    // enough unique elements.
    size_t unique_size = std::min<size_t>(w.size(), 1);
    for (size_t i = 1; i < w.size(); ++i) {
      if (w[i] != w[i - 1]) {
        ++unique_size;
        if (unique_size == codebook_size) break;
      }
    }
    codebook_size = unique_size;

    // Initialize the cb with median.
    cb.push_back(w.empty() ? 0.0f : w[w.size() / 2]);

    std::mt19937 mt(0);
    while (cb.size() < codebook_size) {
      std::vector<float> probs(w.size());
      for (int i = 0; i < w.size(); ++i) {
        const int c = encode(cb, w[i]);
        const float d = dist(cb[c], w[i]);
        probs[i] = d * d;
      }
      // Samples one item with the prob distribution of d*d.
      std::discrete_distribution<int> distribution(probs.begin(), probs.end());
      for (int batch = 0; batch < batch_size && cb.size() < codebook_size;
           ++batch) {
        cb.push_back(w[distribution(mt)]);
      }
      std::sort(cb.begin(), cb.end());
      cb.erase(std::unique(cb.begin(), cb.end()), cb.end());
    }
  }

  // Main Kmeans loop
  {
    constexpr int kMaxIteration = 16;
    for (int iter = 0; iter < kMaxIteration; ++iter) {
      std::vector<std::vector<int>> cluster(codebook_size);
      float total_loss = 0.0;
      float max_loss = 0.0;
      for (int i = 0; i < weights.size(); ++i) {
        const int c = encode(cb, weights[i]);
        const float loss = dist(cb[c], weights[i]);
        total_loss += loss;
        max_loss = std::max(loss, max_loss);
        cluster[c].emplace_back(i);
      }

      LOG(INFO) << "loss=" << total_loss / weights.size()
                << " max_loss=" << max_loss;

      std::vector<float> new_cb = cb;
      std::vector<double> cluster_means(cluster.size(), 0.0);
      std::vector<int> dead_clusters;
      for (int i = 0; i < cluster.size(); ++i) {
        const auto& v = cluster[i];
        if (v.empty()) {
          dead_clusters.push_back(i);
          continue;
        }
        double sum = 0.0;
        for (const int n : v) sum += weights[n];
        cluster_means[i] = sum / v.size();
        new_cb[i] = static_cast<float>(cluster_means[i]);
      }

      // Revive empty or low-value clusters by splitting high-SSE donors,
      // leaving the final iteration as a pure Lloyd refinement step.
      if (iter + 1 < kMaxIteration) {
        struct Donor {
          double split_gain;
          int idx;
          float left_mean;
          float right_mean;
        };
        std::vector<Donor> donors;
        for (int i = 0; i < cluster.size(); ++i) {
          const auto& v = cluster[i];
          if (v.size() < 2) continue;
          const double mean = cluster_means[i];
          double left_sum = 0.0;
          double right_sum = 0.0;
          int left_count = 0;
          int right_count = 0;
          for (const int n : v) {
            if (static_cast<double>(weights[n]) < mean) {
              left_sum += weights[n];
              ++left_count;
            } else {
              right_sum += weights[n];
              ++right_count;
            }
          }
          if (left_count > 0 && right_count > 0) {
            const double left_mean_d = left_sum / left_count;
            const double right_mean_d = right_sum / right_count;
            const float left_mean = static_cast<float>(left_mean_d);
            const float right_mean = static_cast<float>(right_mean_d);
            if (left_mean < right_mean) {
              const double diff = right_mean_d - left_mean_d;
              const double split_gain =
                  (static_cast<double>(left_count) * right_count /
                   (left_count + right_count)) *
                  diff * diff;
              if (split_gain > 0.0) {
                donors.push_back({split_gain, i, left_mean, right_mean});
              }
            }
          }
        }
        std::sort(donors.begin(), donors.end(),
                  [](const Donor& a, const Donor& b) {
                    if (a.split_gain != b.split_gain) {
                      return a.split_gain > b.split_gain;
                    }
                    return a.idx < b.idx;
                  });

        std::vector<bool> used(cluster.size(), false);
        std::size_t donor_idx = 0;
        int revived = 0;

        // First, revive strictly empty clusters at zero merge cost.
        for (const int dead : dead_clusters) {
          if (donor_idx >= donors.size()) break;
          const Donor& d = donors[donor_idx++];
          new_cb[d.idx] = d.left_mean;
          new_cb[dead] = d.right_mean;
          used[d.idx] = true;
          used[dead] = true;
          ++revived;
        }

        // Next, reclaim underused centroids by merging adjacent pairs whenever
        // splitting a high-SSE donor reduces total SSE more than the merge
        // increases it.
        if (donor_idx < donors.size()) {
          struct MergeCandidate {
            double merge_cost;
            int left_idx;
            int right_idx;
          };
          std::vector<MergeCandidate> merges;
          int prev_non_empty = -1;
          for (int i = 0; i < cluster.size(); ++i) {
            if (cluster[i].empty()) continue;
            if (prev_non_empty >= 0 && !used[prev_non_empty] && !used[i]) {
              const double n_left =
                  static_cast<double>(cluster[prev_non_empty].size());
              const double n_right = static_cast<double>(cluster[i].size());
              const double diff =
                  cluster_means[i] - cluster_means[prev_non_empty];
              const double merge_cost =
                  (n_left * n_right / (n_left + n_right)) * diff * diff;
              merges.push_back({merge_cost, prev_non_empty, i});
            }
            prev_non_empty = i;
          }
          std::sort(merges.begin(), merges.end(),
                    [](const MergeCandidate& a, const MergeCandidate& b) {
                      if (a.merge_cost != b.merge_cost) {
                        return a.merge_cost < b.merge_cost;
                      }
                      return a.left_idx < b.left_idx;
                    });

          for (const MergeCandidate& m : merges) {
            if (used[m.left_idx] || used[m.right_idx]) continue;
            while (donor_idx < donors.size() && used[donors[donor_idx].idx]) {
              ++donor_idx;
            }
            if (donor_idx >= donors.size()) break;
            const Donor& d = donors[donor_idx];
            if (d.idx == m.left_idx || d.idx == m.right_idx) continue;
            if (d.split_gain <= m.merge_cost) break;

            const double n_left =
                static_cast<double>(cluster[m.left_idx].size());
            const double n_right =
                static_cast<double>(cluster[m.right_idx].size());
            const double merged_mean = (n_left * cluster_means[m.left_idx] +
                                        n_right * cluster_means[m.right_idx]) /
                                       (n_left + n_right);
            new_cb[m.left_idx] = static_cast<float>(merged_mean);
            new_cb[m.right_idx] = d.right_mean;
            new_cb[d.idx] = d.left_mean;
            used[m.left_idx] = true;
            used[m.right_idx] = true;
            used[d.idx] = true;
            ++donor_idx;
            ++revived;
          }
        }

        if (revived > 0) {
          LOG(INFO) << "Revived " << revived << " clusters.";
        }
      }

      std::sort(new_cb.begin(), new_cb.end());
      cb = std::move(new_cb);
    }
  }

  index->reserve(weights.size());
  for (const auto weight : weights) index->push_back(encode(cb, weight));

  LOG(INFO) << "Quantization complete. Codebook size=" << cb.size();
  *codebook = std::move(cb);

  return absl::OkStatus();
}

}  // namespace subako_nlp::quantization
