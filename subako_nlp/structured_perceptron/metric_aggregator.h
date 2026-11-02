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

#ifndef SUBAKO_NLP_STRUCTURED_PERCEPTRON_METRIC_AGGREGATOR_H_
#define SUBAKO_NLP_STRUCTURED_PERCEPTRON_METRIC_AGGREGATOR_H_

#include "absl/status/status.h"
#include "absl/strings/string_view.h"
#include "subako_nlp/structured_perceptron/evaluation.pb.h"

namespace subako_nlp::evaluation {

// Aggregates confusion matrix of one instance and
// calculates corpus-wise metrics, including precision,
// recall, f-score, and accuracy.
class MetricAggregator {
 public:
  MetricAggregator();
  ~MetricAggregator();

  void Add(const ConfusionMatrix& cmatrix);
  void Merge(const MetricAggregator& other);

  void Clear();

  bool IsValid() const;

  // Macro scores.
  float precision() const;
  float recall() const;
  float fscore() const;
  float accuracy() const;

  // Word-level exact match accuracy (exact / number of instances).
  float exact_accuracy() const;
  int size() const { return size_; }

  // Micro scores.
  float micro_precision() const;
  float micro_recall() const;
  float micro_fscore() const;
  float micro_accuracy() const;

  absl::Status Save(absl::string_view prefix, Metrics* metrics) const;

 private:
  ConfusionMatrix cmatrix_;
  int size_ = 0;
  float micro_precision_ = 0.0;
  float micro_recall_ = 0.0;
  float micro_accuracy_ = 0.0;
  float micro_fscore_ = 0.0;
};

}  // namespace subako_nlp::evaluation

#endif  // SUBAKO_NLP_STRUCTURED_PERCEPTRON_METRIC_AGGREGATOR_H_
