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

#include "subako_nlp/structured_perceptron/metric.h"

#include <string>

#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "google/protobuf/repeated_ptr_field.h"
#include "subako_nlp/structured_perceptron/evaluation.pb.h"

namespace subako_nlp::evaluation {

void AddMetric(absl::string_view name, float value, Metrics* metrics) {
  CHECK(metrics != nullptr);
  AddMetric(name, value, metrics->mutable_metrics());
}

void AddMetric(absl::string_view name, float value,
               google::protobuf::RepeatedPtrField<Metric>* metrics) {
  CHECK(metrics != nullptr);
  CHECK(!name.empty());
  auto& metric = *metrics->Add();
  metric.set_name(name);
  metric.set_float_value(value);
}

Metric GetMetricWithName(const Metrics& metrics, absl::string_view name) {
  for (const auto& metric : metrics.metrics()) {
    if (metric.name() == name) return metric;
  }
  LOG(FATAL) << "Cannot find metric with name:" << name;
}

std::string MetricsToTSV(const Metrics& metrics) {
  std::string result;
  for (const Metric& metric : metrics.metrics()) {
    absl::StrAppend(&result, metric.name(), "\t", MetricValueToString(metric),
                    "\n");
  }
  return result;
}

Metrics MetricsCat(absl::Span<const Metrics> metrics) {
  Metrics result;

  for (const auto& m : metrics)
    for (const auto& metric : m.metrics()) *(result.add_metrics()) = metric;

  return result;
}

}  // namespace subako_nlp::evaluation
