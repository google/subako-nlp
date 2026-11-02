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

#include "subako_nlp/structured_perceptron/metric_aggregator.h"

#include <cstddef>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "gloop/util/status/ret_check.h"
#include "subako_nlp/structured_perceptron/evaluation.pb.h"

namespace subako_nlp::evaluation {

namespace {
template <typename S, typename T>
float safe_div(S x, T y) {
  return y == 0 ? 0.0 : 1.0 * x / y;
}

float precision_internal(const ConfusionMatrix& cmatrix) {
  return safe_div(cmatrix.true_positive(),
                  cmatrix.true_positive() + cmatrix.false_positive());
}

float recall_internal(const ConfusionMatrix& cmatrix) {
  return safe_div(cmatrix.true_positive(),
                  cmatrix.true_positive() + cmatrix.false_negative());
}

float fscore_internal(const ConfusionMatrix& cmatrix) {
  const float p = precision_internal(cmatrix);
  const float r = recall_internal(cmatrix);
  return safe_div(2 * p * r, p + r);
}

float accuracy_internal(const ConfusionMatrix& cmatrix) {
  return safe_div(cmatrix.true_positive() + cmatrix.true_negative(),
                  (cmatrix.true_positive() + cmatrix.false_positive() +
                   cmatrix.false_negative() + cmatrix.true_negative()));
}

}  // namespace

MetricAggregator::MetricAggregator() = default;
MetricAggregator::~MetricAggregator() = default;

void MetricAggregator::Add(const ConfusionMatrix& cmatrix) {
  if (cmatrix.exact() == 0 && cmatrix.true_positive() == 0 &&
      cmatrix.false_negative() == 0 && cmatrix.false_positive() == 0 &&
      cmatrix.true_negative() == 0)
    return;

  ++size_;
  cmatrix_.set_exact(cmatrix_.exact() + cmatrix.exact());
  cmatrix_.set_true_positive(cmatrix_.true_positive() +
                             cmatrix.true_positive());
  cmatrix_.set_false_negative(cmatrix_.false_negative() +
                              cmatrix.false_negative());
  cmatrix_.set_false_positive(cmatrix_.false_positive() +
                              cmatrix.false_positive());
  cmatrix_.set_true_negative(cmatrix_.true_negative() +
                             cmatrix.true_negative());
  micro_precision_ += precision_internal(cmatrix);
  micro_recall_ += recall_internal(cmatrix);
  micro_accuracy_ += accuracy_internal(cmatrix);
  micro_fscore_ += fscore_internal(cmatrix);
}

void MetricAggregator::Merge(const MetricAggregator& other) {
  size_ += other.size_;
  cmatrix_.set_exact(cmatrix_.exact() + other.cmatrix_.exact());
  cmatrix_.set_true_positive(cmatrix_.true_positive() +
                             other.cmatrix_.true_positive());
  cmatrix_.set_false_negative(cmatrix_.false_negative() +
                              other.cmatrix_.false_negative());
  cmatrix_.set_false_positive(cmatrix_.false_positive() +
                              other.cmatrix_.false_positive());
  cmatrix_.set_true_negative(cmatrix_.true_negative() +
                             other.cmatrix_.true_negative());

  // micro_*_ fields store the running sum of per-instance metric scores.
  // These sums are divided by size_ when micro_*() getter methods are called.
  micro_precision_ += other.micro_precision_;
  micro_recall_ += other.micro_recall_;
  micro_accuracy_ += other.micro_accuracy_;
  micro_fscore_ += other.micro_fscore_;
}

void MetricAggregator::Clear() {
  cmatrix_.Clear();
  size_ = 0;
  micro_precision_ = micro_recall_ = micro_accuracy_ = micro_fscore_ = 0.0;
}

bool MetricAggregator::IsValid() const {
  return (cmatrix_.exact() >= 0 && cmatrix_.true_positive() >= 0 &&
          cmatrix_.false_positive() >= 0 && cmatrix_.false_negative() >= 0 &&
          cmatrix_.true_negative() >= 0);
}

float MetricAggregator::precision() const {
  return precision_internal(cmatrix_);
}

float MetricAggregator::recall() const { return recall_internal(cmatrix_); }

float MetricAggregator::fscore() const { return fscore_internal(cmatrix_); }

float MetricAggregator::accuracy() const { return accuracy_internal(cmatrix_); }

float MetricAggregator::exact_accuracy() const {
  return size_ > 0 ? 1.0f * cmatrix_.exact() / size_ : 0.0f;
}

float MetricAggregator::micro_precision() const {
  return safe_div(micro_precision_, size_);
}

float MetricAggregator::micro_recall() const {
  return safe_div(micro_recall_, size_);
}

float MetricAggregator::micro_fscore() const {
  return safe_div(micro_fscore_, size_);
}

float MetricAggregator::micro_accuracy() const {
  return safe_div(micro_accuracy_, size_);
}

absl::Status MetricAggregator::Save(absl::string_view prefix,
                                    Metrics* metrics) const {
  RET_CHECK(metrics);

  auto& metrics_field = *metrics->mutable_metrics();
  auto add = [&](absl::string_view name, float v) {
    auto* metric = metrics_field.Add();
    metric->set_name(prefix.empty() ? name : absl::StrCat(prefix, "/", name));
    metric->set_float_value(v);
  };
  auto add_int = [&](absl::string_view name, float v) {
    auto* metric = metrics_field.Add();
    metric->set_name(prefix.empty() ? name : absl::StrCat(prefix, "/", name));
    metric->set_int32_value(v);
  };
  constexpr std::size_t kNumMetrics = 15;
  metrics_field.Reserve(metrics_field.size() + kNumMetrics);

  add_int("size", size_);
  add_int("exact", cmatrix_.exact());
  add_int("true_positive", cmatrix_.true_positive());
  add_int("false_negative", cmatrix_.false_negative());
  add_int("false_positive", cmatrix_.false_positive());
  add_int("true_negative", cmatrix_.true_negative());
  add("precision", precision());
  add("recall", recall());
  add("fscore", fscore());
  add("accuracy", accuracy());
  add("exact_accuracy", exact_accuracy());
  add("micro_precision", micro_precision());
  add("micro_recall", micro_recall());
  add("micro_fscore", micro_fscore());
  add("micro_accuracy", micro_accuracy());

  return absl::OkStatus();
}

}  // namespace subako_nlp::evaluation
