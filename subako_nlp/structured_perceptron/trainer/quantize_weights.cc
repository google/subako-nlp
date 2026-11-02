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
      for (int i = 0; i < cluster.size(); ++i) {
        const auto& v = cluster[i];
        if (cluster[i].empty()) continue;
        float sum = 0.0;
        for (const int n : v) sum += weights[n];
        new_cb[i] = sum / v.size();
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
