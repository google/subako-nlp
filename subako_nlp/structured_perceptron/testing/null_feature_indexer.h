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

#ifndef SUBAKO_NLP_STRUCTURED_PERCEPTRON_TESTING_NULL_FEATURE_INDEXER_H_
#define SUBAKO_NLP_STRUCTURED_PERCEPTRON_TESTING_NULL_FEATURE_INDEXER_H_

#include <cstddef>

#include "absl/status/status.h"
#include "absl/types/span.h"
#include "subako_nlp/structured_perceptron/feature.h"
#include "subako_nlp/structured_perceptron/feature_indexer.h"
#include "subako_nlp/structured_perceptron/feature_indexer.lite.fbs.h"

namespace subako_nlp {

class NullFeatureIndexer : public BaseFeatureIndexer {
 public:
  NullFeatureIndexer()
      : BaseFeatureIndexer(FeatureIndexerHashFunction::FARMHASH32) {}

  absl::Status status() const final { return absl::OkStatus(); }

  IndexedFloatFeature::IndexType idFromFingerprint(
      IndexedFloatFeature::IndexType fp) const final {
    return IndexedFloatFeature::kInvalidIndex;
  }

  std::size_t size() const final { return 0; }
  float Dot(absl::Span<const IndexedFloatFeature> fv) const final { return 0; }
  using BaseFeatureIndexer::Dot;
  float GetWeight(IndexedFloatFeature::IndexType index) const final {
    return 0;
  }
};

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_STRUCTURED_PERCEPTRON_TESTING_NULL_FEATURE_INDEXER_H_
