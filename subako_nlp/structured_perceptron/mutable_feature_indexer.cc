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

#include "subako_nlp/structured_perceptron/mutable_feature_indexer.h"

#include "absl/status/status.h"
#include "subako_nlp/structured_perceptron/feature_indexer.lite.fbs.h"
#include "subako_nlp/structured_perceptron/feature_indexer_build.h"

namespace subako_nlp {

absl::Status MutableFeatureIndexer::Load(
    const FeatureIndexerData* feature_indexer_data) {
  return LoadFeatureIndexerData(feature_indexer_data, dic_, weight_vector_,
                                hash_fn_);
}

}  // namespace subako_nlp
