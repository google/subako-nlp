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

#ifndef SUBAKO_NLP_STRUCTURED_PERCEPTRON_METRIC_H_
#define SUBAKO_NLP_STRUCTURED_PERCEPTRON_METRIC_H_

#include <string>

#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "google/protobuf/repeated_field.h"
#include "google/protobuf/repeated_ptr_field.h"
#include "subako_nlp/structured_perceptron/evaluation.pb.h"

namespace subako_nlp::evaluation {

// Add new metric with `name` and `value` to `metrics`.
void AddMetric(absl::string_view name, float value, Metrics* metrics);
void AddMetric(absl::string_view name, float value,
               google::protobuf::RepeatedPtrField<Metric>* metrics);

// Removes the metrics with `name` in `names` from the `metrics`.
template <typename C>
void RemoveMetrics(const C& names, Metrics* metrics) {
  absl::flat_hash_set<absl::string_view> names_set(names.begin(), names.end());
  google::protobuf::erase_if(*metrics->mutable_metrics(),
                             [&names_set](const Metric& metric) {
                               return names_set.contains(metric.name());
                             });
}

// Returns the metric with `name`.
// Crashes if no metric is found.
Metric GetMetricWithName(const Metrics& metrics, absl::string_view name);

// Export metrics as TSV.
std::string MetricsToTSV(const Metrics& metrics);

// Merges multiple metrics.
Metrics MetricsCat(absl::Span<const Metrics> metrics);

inline double GetMetricValue(const Metric& metric) {
  switch (metric.value_case()) {
    case Metric::kFloatValue:
      return metric.float_value();
    case Metric::kInt32Value:
      return metric.int32_value();
    case Metric::VALUE_NOT_SET:
      return 0;
  }
}

inline std::string MetricValueToString(const Metric& metric) {
  switch (metric.value_case()) {
    case Metric::kFloatValue:
      return absl::StrCat(metric.float_value());
    case Metric::kInt32Value:
      return absl::StrCat(metric.int32_value());
    case Metric::VALUE_NOT_SET:
      return "";
  }
}

// Comparators for Metric.
// When `loss_metric` is true, flip the inequality.
inline bool operator==(const Metric& a, const Metric& b) {
  CHECK_EQ(a.name(), b.name());
  CHECK_EQ(a.loss_metric(), b.loss_metric());
  return GetMetricValue(a) == GetMetricValue(b);
}

inline bool operator<(const Metric& a, const Metric& b) {
  CHECK_EQ(a.name(), b.name());
  CHECK_EQ(a.loss_metric(), b.loss_metric());
  return a.loss_metric() ? GetMetricValue(a) > GetMetricValue(b)
                         : GetMetricValue(a) < GetMetricValue(b);
}

inline bool operator>(const Metric& a, const Metric& b) {
  CHECK_EQ(a.name(), b.name());
  CHECK_EQ(a.loss_metric(), b.loss_metric());
  return a.loss_metric() ? GetMetricValue(a) < GetMetricValue(b)
                         : GetMetricValue(a) > GetMetricValue(b);
}

inline bool operator!=(const Metric& a, const Metric& b) { return !(a == b); }
inline bool operator<=(const Metric& a, const Metric& b) { return !(a > b); }
inline bool operator>=(const Metric& a, const Metric& b) { return !(a < b); }

}  // namespace subako_nlp::evaluation
#endif  // SUBAKO_NLP_STRUCTURED_PERCEPTRON_METRIC_H_
