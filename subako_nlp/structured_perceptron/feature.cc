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

#include "subako_nlp/structured_perceptron/feature.h"

#include <algorithm>
#include <cstddef>
#include <ostream>
#include <string>
#include <utility>

#include "absl/container/flat_hash_map.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"

namespace subako_nlp {

std::ostream& operator<<(std::ostream& out,
                         const IndexedFloatFeature& feature) {
  return out << "Feature(" << feature.index << ", " << feature.value << ")";
}

std::ostream& operator<<(std::ostream& out, const DebugFeature& feature) {
  return out << "DebugFeature(" << feature.key << ", " << feature.value << ", "
             << feature.index << ", " << feature.score << ")";
}

float SparseIndexedFloatFeatureVector::Dot(
    const SparseIndexedFloatFeatureVector& fvec1,
    const SparseIndexedFloatFeatureVector& fvec2) {
  float result = 0.0;

  if (&fvec1 == &fvec2) {
    for (const auto [_, val] : fvec1) {
      result += val * val;
    }
  } else {
    absl::flat_hash_map<IndexedFloatFeature::IndexType, float> fvec;
    fvec.reserve(fvec1.size());
    for (const auto [index, value] : fvec1) {
      fvec[index] += value;
    }

    for (const auto [index, value] : fvec2) {
      result += fvec[index] * value;
    }
  }

  return result;
}

void SparseIndexedFloatFeatureVector::Sort() {
  std::sort(begin(), end(),
            [](const IndexedFloatFeature& a, const IndexedFloatFeature& b) {
              return a.index < b.index;
            });
}

void SparseIndexedFloatFeatureVector::Compress() {
  if (empty()) return;

  // First, sort by index.
  Sort();

  // Within each same-index span, sort values (for determinism) and sum them.
  std::size_t prev_end = 0;
  constexpr auto sum_span = [](IndexedFloatFeature* begin, std::size_t n) {
    std::sort(begin, begin + n,
              [](const IndexedFloatFeature& a, const IndexedFloatFeature& b) {
                return a.value < b.value;
              });
    for (std::size_t i = 1; i < n; ++i) begin->value += begin[i].value;
  };
  for (std::size_t i = 1; i < size(); ++i) {
    if ((*this)[i - 1].index != (*this)[i].index) {
      sum_span((*this).data() + prev_end, i - prev_end);
      prev_end = i;
    }
  }
  sum_span((*this).data() + prev_end, size() - prev_end);

  // Finally, remove all features except the first in each span.

  // Find the first element to remove:
  const auto should_remove = [this](std::size_t i) -> bool {
    return (*this)[i - 1].index == (*this)[i].index || (*this)[i].value == 0.0;
  };
  std::size_t first = 0;
  if ((*this)[0].value != 0) {
    while (++first < size())
      if (should_remove(first)) break;
    if (first == size()) return;
  }
  std::size_t cur = first;
  while (++cur != size()) {
    if (!should_remove(cur)) {
      (*this)[first] = (*this)[cur];
      ++first;
    }
  }
  resize(first);
}

bool SparseIndexedFloatFeatureVector::ParseFromString(absl::string_view line) {
  clear();
  if (line.empty()) return true;

  IndexedFloatFeature::IndexType index = 0;
  float value = 0.0;
  for (const auto& token : absl::StrSplit(line, absl::ByAnyChar("\t "))) {
    const std::pair<std::string, std::string> kv = absl::StrSplit(token, ':');
    if (!absl::SimpleAtoi(kv.first, &index)) return false;
    if (!absl::SimpleAtof(kv.second, &value)) return false;
    if (index == IndexedFloatFeature::kInvalidIndex) return false;
    this->push_back({index, value});
  }
  return true;
}

std::string ToString(absl::Span<const IndexedFloatFeature> fvec) {
  std::string result;
  for (std::size_t i = 0; i < fvec.size(); ++i) {
    if (i > 0) result += ' ';
    absl::StrAppend(&result, fvec[i].index, ":", fvec[i].value);
  }
  return result;
}

std::string SparseIndexedFloatFeatureVector::ToString() const {
  return ::subako_nlp::ToString(absl::MakeConstSpan(*this));
}

bool DenseFloatFeatureVector::ParseFromString(absl::string_view line) {
  clear();
  if (line.empty()) return true;

  float value = 0.0;
  for (const auto& token : absl::StrSplit(line, absl::ByAnyChar("\t "))) {
    if (!absl::SimpleAtof(token, &value)) return false;
    this->push_back(value);
  }
  return true;
}

std::string DenseFloatFeatureVector::ToString() const {
  std::string result;
  for (std::size_t i = 0; i < size(); ++i) {
    if (i > 0) result += ' ';
    absl::StrAppend(&result, (*this)[i]);
  }

  return result;
}
}  // namespace subako_nlp
