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

#ifndef SUBAKO_NLP_STRUCTURED_PERCEPTRON_FEATURE_H_
#define SUBAKO_NLP_STRUCTURED_PERCEPTRON_FEATURE_H_

#include <cmath>
#include <cstdint>
#include <iosfwd>
#include <limits>
#include <ostream>
#include <string>
#include <vector>

#include "absl/strings/string_view.h"
#include "absl/types/span.h"

namespace subako_nlp {

struct IndexedFloatFeature {
  using IndexType = std::uint32_t;
  static constexpr IndexType kInvalidIndex =
      std::numeric_limits<IndexedFloatFeature::IndexType>::max();

  IndexType index = 0;
  float value = 0;

  void Clear() {
    index = 0;
    value = 0;
  }
};

std::ostream& operator<<(std::ostream& out, const IndexedFloatFeature& feature);

struct DebugFeature {
  std::string key;
  float value;
  // The index used by the FeatureIndexer.
  IndexedFloatFeature::IndexType index;
  float score;
  // The fingerprint corresponding to key used to obtain the index. In the
  // simplest case, this fingerprint is obtained with
  // Fingerprint32(key); however, in some cases when a feature is
  // constructed from other features (e.g., ngrams), the fingerprint is
  // constructed from the fingerprints of its constituent features.
  //
  // Independently to how the fingerprint is constructed, it determines the
  // identity of the feature. The index for a given fingerprint for accessing
  // the associated feature scores.
  IndexedFloatFeature::IndexType fingerprint;
};

std::ostream& operator<<(std::ostream& out, const DebugFeature& feature);

using DebugFeatureVector = std::vector<DebugFeature>;

// Sparse feature vector.
class SparseIndexedFloatFeatureVector
    : public std::vector<IndexedFloatFeature> {
 public:
  // fvec += fvec2
  SparseIndexedFloatFeatureVector& operator+=(
      const SparseIndexedFloatFeatureVector& fvec) {
    this->reserve(this->size() + fvec.size());
    for (const IndexedFloatFeature& feature : fvec) this->emplace_back(feature);
    return *this;
  }

  // fvec -= fvec2
  SparseIndexedFloatFeatureVector& operator-=(
      const SparseIndexedFloatFeatureVector& fvec) {
    this->reserve(this->size() + fvec.size());
    for (const auto [index, value] : fvec) this->push_back({index, -value});
    return *this;
  }

  // -fvec
  SparseIndexedFloatFeatureVector operator-() {
    SparseIndexedFloatFeatureVector fvec;
    fvec.reserve(this->size());
    for (const auto [index, value] : *this) fvec.push_back({index, -value});
    return fvec;
  }

  // fvec += w;
  SparseIndexedFloatFeatureVector& operator+=(float w) {
    for (IndexedFloatFeature& feature : *this) feature.value += w;
    return *this;
  }

  // fvec -= w;
  SparseIndexedFloatFeatureVector& operator-=(float w) {
    return (*this) += (-w);
  }

  // fvec *= w;
  SparseIndexedFloatFeatureVector& operator*=(float w) {
    for (IndexedFloatFeature& feature : *this) feature.value *= w;
    return *this;
  }

  // fvec /= w;
  SparseIndexedFloatFeatureVector& operator/=(float w) {
    return (*this) *= (1.0 / w);
  }

  // fvec1 * fvec2
  static float Dot(const SparseIndexedFloatFeatureVector& fvec1,
                   const SparseIndexedFloatFeatureVector& fvec2);

  // Sorts internal feature index in ascending order.
  void Sort();

  // Merges redundant indexes.
  // Must call compress before calling dot products over two vectors.
  void Compress();

  // Serialization.
  bool ParseFromString(absl::string_view line);

  // Deserialization (mostly for testing)
  std::string ToString() const;
};

std::string ToString(absl::Span<const IndexedFloatFeature> fvec);

// Dense feature vector.
class DenseFloatFeatureVector : public std::vector<float> {
 public:
  // wvec += w;
  DenseFloatFeatureVector& operator+=(float w) {
    for (float& v : *this) v += w;
    return *this;
  }

  // wvec -= w;
  DenseFloatFeatureVector& operator-=(float w) { return *this += (-w); }

  // wvec *= w;
  DenseFloatFeatureVector& operator*=(float w) {
    for (float& v : *this) v *= w;
    return *this;
  }

  // wvec /= w;
  DenseFloatFeatureVector& operator/=(float w) { return (*this) *= (1.0 / w); }

  // -wvec
  DenseFloatFeatureVector operator-() {
    *this *= -1.0;
    return *this;
  }

  // wvec += fvec;
  DenseFloatFeatureVector& operator+=(
      const SparseIndexedFloatFeatureVector& fvec) {
    for (const auto [idx, val] : fvec) {
      if (static_cast<int>(this->size()) <= idx) resize(idx + 1, 0.0);
      (*this)[idx] += val;
    }
    return *this;
  }

  // wvec -= fvec;
  DenseFloatFeatureVector& operator-=(
      const SparseIndexedFloatFeatureVector& fvec) {
    SparseIndexedFloatFeatureVector tmp = fvec;
    return (*this) += (-tmp);
  }

  void MaybeExpand(int index, float v = 0.0) {
    if (static_cast<int>(size()) <= index) resize(index + 1, v);
  }

  // Serialization.
  bool ParseFromString(absl::string_view line);
  std::string ToString() const;

  // Returns non zero dimension size.
  int non_zero_size() const {
    int size = 0;
    for (float f : *this) {
      if (f != 0.0) ++size;
    }
    return size;
  }
};

inline SparseIndexedFloatFeatureVector operator+(
    const SparseIndexedFloatFeatureVector& fvec1,
    const SparseIndexedFloatFeatureVector& fvec2) {
  SparseIndexedFloatFeatureVector fvec = fvec1;
  fvec += fvec2;
  return fvec;
}

inline SparseIndexedFloatFeatureVector operator-(
    const SparseIndexedFloatFeatureVector& fvec1,
    const SparseIndexedFloatFeatureVector& fvec2) {
  SparseIndexedFloatFeatureVector fvec = fvec1;
  fvec -= fvec2;
  return fvec;
}

inline SparseIndexedFloatFeatureVector operator*(
    float w, const SparseIndexedFloatFeatureVector& fvec) {
  SparseIndexedFloatFeatureVector tmp = fvec;
  tmp *= w;
  return tmp;
}

inline SparseIndexedFloatFeatureVector operator*(
    const SparseIndexedFloatFeatureVector& fvec, float w) {
  return w * fvec;
}

inline SparseIndexedFloatFeatureVector operator+(
    const SparseIndexedFloatFeatureVector& fvec, float w) {
  SparseIndexedFloatFeatureVector tmp = fvec;
  tmp += w;
  return tmp;
}

inline SparseIndexedFloatFeatureVector operator-(
    const SparseIndexedFloatFeatureVector& fvec, float w) {
  SparseIndexedFloatFeatureVector tmp = fvec;
  tmp -= w;
  return tmp;
}

inline SparseIndexedFloatFeatureVector operator/(
    const SparseIndexedFloatFeatureVector& fvec, float w) {
  SparseIndexedFloatFeatureVector tmp = fvec;
  tmp /= w;
  return tmp;
}

inline float operator*(const float* w,
                       const SparseIndexedFloatFeatureVector& v) {
  float result = 0.0;
  for (const auto [index, value] : v) result += w[index] * value;
  return result;
}

inline float operator*(const float* w,
                       absl::Span<const IndexedFloatFeature> v) {
  float result = 0.0;
  for (const auto [index, value] : v) result += w[index] * value;
  return result;
}

inline float operator*(const DenseFloatFeatureVector& w,
                       const SparseIndexedFloatFeatureVector& fvec) {
  float result = 0.0;
  for (const auto [idx, val] : fvec) {
    if (static_cast<int>(w.size()) <= idx) continue;
    result += w[idx] * val;
  }
  return result;
}

inline float operator*(const DenseFloatFeatureVector& w,
                       absl::Span<const IndexedFloatFeature> fvec) {
  float result = 0.0;
  for (const auto [idx, val] : fvec) {
    if (idx >= w.size()) continue;
    result += w[idx] * val;
  }
  return result;
}

inline float operator*(const SparseIndexedFloatFeatureVector& fvec,
                       const DenseFloatFeatureVector& w) {
  return w * fvec;
}

inline float operator*(absl::Span<const IndexedFloatFeature> fvec,
                       const DenseFloatFeatureVector& w) {
  return w * fvec;
}

inline float operator*(const SparseIndexedFloatFeatureVector& fvec,
                       const float* w) {
  return w * fvec;
}

inline float operator*(absl::Span<const IndexedFloatFeature> fvec,
                       const float* w) {
  return w * fvec;
}

inline float operator*(const SparseIndexedFloatFeatureVector& fvec1,
                       const SparseIndexedFloatFeatureVector& fvec2) {
  return SparseIndexedFloatFeatureVector::Dot(fvec1, fvec2);
}

// Uses the following alias for better understanding.
using FloatFeatureWeightVector = DenseFloatFeatureVector;
using IndexedFloatFeatureVector = SparseIndexedFloatFeatureVector;

}  // namespace subako_nlp
#endif  // SUBAKO_NLP_STRUCTURED_PERCEPTRON_FEATURE_H_
