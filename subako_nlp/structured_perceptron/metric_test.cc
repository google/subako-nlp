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

#include "absl/status/status_matchers.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/structured_perceptron/evaluation.pb.h"

namespace subako_nlp::evaluation {
namespace {

using ::protobuf_matchers::EqualsProto;

TEST(MetricTest, MetricCompareTest) {
  Metric a, b, c;
  a.set_float_value(1.0);
  b.set_float_value(1.0);
  c.set_float_value(2.0);

  EXPECT_TRUE(a == b);
  EXPECT_FALSE(a != b);
  EXPECT_FALSE(a > b);
  EXPECT_FALSE(a < b);
  EXPECT_TRUE(a >= b);
  EXPECT_TRUE(a <= b);

  EXPECT_FALSE(a == c);
  EXPECT_TRUE(a != c);
  EXPECT_FALSE(a > c);
  EXPECT_TRUE(a < c);
  EXPECT_FALSE(a >= c);
  EXPECT_TRUE(a <= c);

  a.set_loss_metric(true);
  b.set_loss_metric(true);
  c.set_loss_metric(true);

  EXPECT_TRUE(a == b);
  EXPECT_FALSE(a != b);
  EXPECT_FALSE(a > b);
  EXPECT_FALSE(a < b);
  EXPECT_TRUE(a >= b);
  EXPECT_TRUE(a <= b);

  EXPECT_FALSE(a == c);
  EXPECT_TRUE(a != c);
  EXPECT_TRUE(a > c);
  EXPECT_FALSE(a < c);
  EXPECT_TRUE(a >= c);
  EXPECT_FALSE(a <= c);
}

TEST(MetricTest, AddMetric) {
  Metrics expected;
  auto* m1 = expected.add_metrics();
  m1->set_name("dev/f1");
  m1->set_float_value(0.5);

  Metrics metrics;
  AddMetric("dev/f1", 0.5, &metrics);

  EXPECT_THAT(expected, EqualsProto(metrics));
}

TEST(MetricTest, GetMetricWithNameTest) {
  Metrics metrics;

  metrics.add_metrics()->set_name("foo");
  Metric* expected = metrics.add_metrics();
  expected->set_name("dev/f1");
  expected->set_float_value(0.5);
  metrics.add_metrics()->set_name("bar");

  const auto result = GetMetricWithName(metrics, "dev/f1");
  EXPECT_THAT(*expected, EqualsProto(result));
}

TEST(MetricTest, MetricsCatTest) {
  Metrics m1, m2;
  AddMetric("foo", 0.5, &m1);
  AddMetric("bar", 1.0, &m1);
  AddMetric("buz", 2.0, &m2);

  const auto merged = MetricsCat({m1, m2});
  EXPECT_EQ(3, merged.metrics_size());
  EXPECT_EQ("foo", merged.metrics(0).name());
  EXPECT_EQ("bar", merged.metrics(1).name());
  EXPECT_EQ("buz", merged.metrics(2).name());

  EXPECT_EQ(0.5, merged.metrics(0).float_value());
  EXPECT_EQ(1.0, merged.metrics(1).float_value());
  EXPECT_EQ(2.0, merged.metrics(2).float_value());
}

}  // namespace
}  // namespace subako_nlp::evaluation
