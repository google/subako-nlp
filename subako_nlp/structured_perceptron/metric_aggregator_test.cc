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

#include "absl/status/status_matchers.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/structured_perceptron/evaluation.pb.h"

namespace subako_nlp::evaluation {
namespace {

using ::protobuf_matchers::EqualsProto;

// Expected metric precision.
constexpr float kAbsError = 0.001;

TEST(MetricAggregatorTest, EmptyMetrics) {
  MetricAggregator ma;

  EXPECT_NEAR(0, ma.precision(), kAbsError);
  EXPECT_NEAR(0, ma.recall(), kAbsError);
  EXPECT_NEAR(0, ma.fscore(), kAbsError);
  EXPECT_NEAR(0, ma.accuracy(), kAbsError);
  EXPECT_NEAR(0, ma.exact_accuracy(), kAbsError);
  EXPECT_EQ(0, ma.size());

  EXPECT_NEAR(0, ma.micro_precision(), kAbsError);
  EXPECT_NEAR(0, ma.micro_recall(), kAbsError);
  EXPECT_NEAR(0, ma.micro_fscore(), kAbsError);
  EXPECT_NEAR(0, ma.micro_accuracy(), kAbsError);
}

TEST(MetricAggregatorTest, ClearProducesEmptyAggregator) {
  ConfusionMatrix m1;
  m1.set_exact(0);
  m1.set_true_positive(2);
  m1.set_false_negative(3);
  m1.set_false_positive(4);
  m1.set_true_negative(5);

  MetricAggregator ma;
  ma.Add(m1);

  ma.Clear();

  EXPECT_NEAR(0, ma.precision(), kAbsError);
  EXPECT_NEAR(0, ma.recall(), kAbsError);
  EXPECT_NEAR(0, ma.fscore(), kAbsError);
  EXPECT_NEAR(0, ma.accuracy(), kAbsError);
  EXPECT_NEAR(0, ma.exact_accuracy(), kAbsError);
  EXPECT_EQ(0, ma.size());

  EXPECT_NEAR(0, ma.micro_precision(), kAbsError);
  EXPECT_NEAR(0, ma.micro_recall(), kAbsError);
  EXPECT_NEAR(0, ma.micro_fscore(), kAbsError);
  EXPECT_NEAR(0, ma.micro_accuracy(), kAbsError);
}

TEST(MetricAggregatorTest, EmptyAggregatorIsValid) {
  MetricAggregator ma;
  EXPECT_TRUE(ma.IsValid());
}

TEST(MetricAggregatorTest, SingleMatrixMetrics) {
  ConfusionMatrix m1;
  m1.set_exact(0);
  m1.set_true_positive(2);
  m1.set_false_negative(3);
  m1.set_false_positive(4);
  m1.set_true_negative(5);

  MetricAggregator ma;
  ma.Add(m1);

  EXPECT_NEAR(1.0 * 2 / (2 + 4), ma.precision(), kAbsError);
  EXPECT_NEAR(1.0 * 2 / (2 + 3), ma.recall(), kAbsError);
  EXPECT_NEAR(2 * ma.precision() * ma.recall() / (ma.precision() + ma.recall()),
              ma.fscore(), kAbsError);
  EXPECT_NEAR(1.0 * (2 + 5) / (2 + 3 + 4 + 5), ma.accuracy(), kAbsError);
  EXPECT_NEAR(0.0, ma.exact_accuracy(), kAbsError);
  EXPECT_EQ(1, ma.size());

  EXPECT_NEAR(1.0 * 2 / (2 + 4), ma.micro_precision(), kAbsError);
  EXPECT_NEAR(1.0 * 2 / (2 + 3), ma.micro_recall(), kAbsError);
  EXPECT_NEAR(2 * ma.precision() * ma.recall() / (ma.precision() + ma.recall()),
              ma.micro_fscore(), kAbsError);
  EXPECT_NEAR(1.0 * (2 + 5) / (2 + 3 + 4 + 5), ma.micro_accuracy(), kAbsError);
}

TEST(MetricAggregatorTest, TwoMatrixMetrics) {
  ConfusionMatrix m1;
  m1.set_exact(0);
  m1.set_true_positive(2);
  m1.set_false_negative(3);
  m1.set_false_positive(4);
  m1.set_true_negative(5);

  ConfusionMatrix m2;
  m2.set_exact(0);
  m2.set_true_positive(3);
  m2.set_false_negative(4);
  m2.set_false_positive(5);
  m2.set_true_negative(0);

  MetricAggregator ma;
  ma.Add(m1);
  ma.Add(m2);

  EXPECT_NEAR(1.0 * (2 + 3) / (2 + 4 + 3 + 5), ma.precision(), kAbsError);
  EXPECT_NEAR(1.0 * (2 + 3) / (2 + 3 + 3 + 4), ma.recall(), kAbsError);
  EXPECT_NEAR(2 * ma.precision() * ma.recall() / (ma.precision() + ma.recall()),
              ma.fscore(), kAbsError);
  EXPECT_NEAR(1.0 * (2 + 5 + 3 + 0) / (2 + 3 + 4 + 5 + 3 + 4 + 5 + 0),
              ma.accuracy(), kAbsError);
  EXPECT_NEAR(0.0, ma.exact_accuracy(), kAbsError);
  EXPECT_EQ(2, ma.size());

  EXPECT_NEAR(0.5 * (2.0 / (2 + 4) + 3.0 / (3 + 5)), ma.micro_precision(),
              kAbsError);
  EXPECT_NEAR(0.5 * (2.0 / (2 + 3) + 3.0 / (3 + 4)), ma.micro_recall(),
              kAbsError);
  const float p1 = 2.0 / (2 + 4);
  const float r1 = 2.0 / (2 + 3);
  const float p2 = 3.0 / (3 + 4);
  const float r2 = 3.0 / (3 + 5);
  EXPECT_NEAR(0.5 * 2 * p1 * r1 / (p1 + r1) + 0.5 * 2 * p2 * r2 / (p2 + r2),
              ma.micro_fscore(), kAbsError);
  EXPECT_NEAR(0.5 * (2 + 5) / (2 + 3 + 4 + 5) + 0.5 * (3 + 0) / (3 + 4 + 5 + 0),
              ma.micro_accuracy(), kAbsError);
}

TEST(MetricAggregatorTest, SaveEmpty) {
  MetricAggregator ma;

  Metrics metrics;
  ABSL_ASSERT_OK(ma.Save("train", &metrics));

  EXPECT_THAT(
      metrics,
      EqualsProto(
          R"pb(metrics { name: "train/size" int32_value: 0 }
               metrics { name: "train/exact" int32_value: 0 }
               metrics { name: "train/true_positive" int32_value: 0 }
               metrics { name: "train/false_negative" int32_value: 0 }
               metrics { name: "train/false_positive" int32_value: 0 }
               metrics { name: "train/true_negative" int32_value: 0 }
               metrics { name: "train/precision" float_value: 0 }
               metrics { name: "train/recall" float_value: 0 }
               metrics { name: "train/fscore" float_value: 0 }
               metrics { name: "train/accuracy" float_value: 0 }
               metrics { name: "train/exact_accuracy" float_value: 0 }
               metrics { name: "train/micro_precision" float_value: 0 }
               metrics { name: "train/micro_recall" float_value: 0 }
               metrics { name: "train/micro_fscore" float_value: 0 }
               metrics { name: "train/micro_accuracy" float_value: 0 })pb"));
}

TEST(MetricAggregatorTest, SaveSingle) {
  ConfusionMatrix m1;
  m1.set_exact(0);
  m1.set_true_positive(2);
  m1.set_false_negative(3);
  m1.set_false_positive(4);
  m1.set_true_negative(5);

  MetricAggregator ma;
  ma.Add(m1);

  Metrics metrics;
  ABSL_ASSERT_OK(ma.Save("train", &metrics));

  EXPECT_THAT(
      metrics, EqualsProto(R"pb(
        metrics { name: "train/size" int32_value: 1 }
        metrics { name: "train/exact" int32_value: 0 }
        metrics { name: "train/true_positive" int32_value: 2 }
        metrics { name: "train/false_negative" int32_value: 3 }
        metrics { name: "train/false_positive" int32_value: 4 }
        metrics { name: "train/true_negative" int32_value: 5 }
        metrics { name: "train/precision" float_value: 0.33333334 }
        metrics { name: "train/recall" float_value: 0.4 }
        metrics { name: "train/fscore" float_value: 0.36363637 }
        metrics { name: "train/accuracy" float_value: 0.5 }
        metrics { name: "train/exact_accuracy" float_value: 0 }
        metrics { name: "train/micro_precision" float_value: 0.33333334 }
        metrics { name: "train/micro_recall" float_value: 0.4 }
        metrics { name: "train/micro_fscore" float_value: 0.36363637 }
        metrics { name: "train/micro_accuracy" float_value: 0.5 }
      )pb"));
}

TEST(MetricAggregatorTest, SaveMulti) {
  ConfusionMatrix m1;
  m1.set_exact(0);
  m1.set_true_positive(2);
  m1.set_false_negative(3);
  m1.set_false_positive(4);
  m1.set_true_negative(5);

  ConfusionMatrix m2;
  m2.set_exact(0);
  m2.set_true_positive(3);
  m2.set_false_negative(4);
  m2.set_false_positive(5);
  m2.set_true_negative(0);

  MetricAggregator ma;
  ma.Add(m1);
  ma.Add(m2);

  Metrics metrics;
  ABSL_ASSERT_OK(ma.Save("train", &metrics));

  EXPECT_THAT(metrics, EqualsProto(R"pb(
                metrics { name: "train/size" int32_value: 2 }
                metrics { name: "train/exact" int32_value: 0 }
                metrics { name: "train/true_positive" int32_value: 5 }
                metrics { name: "train/false_negative" int32_value: 7 }
                metrics { name: "train/false_positive" int32_value: 9 }
                metrics { name: "train/true_negative" int32_value: 5 }
                metrics { name: "train/precision" float_value: 0.35714287 }
                metrics { name: "train/recall" float_value: 0.41666666 }
                metrics { name: "train/fscore" float_value: 0.38461536 }
                metrics { name: "train/accuracy" float_value: 0.3846154 }
                metrics { name: "train/exact_accuracy" float_value: 0 }
                metrics { name: "train/micro_precision" float_value: 0.3541667 }
                metrics { name: "train/micro_recall" float_value: 0.41428572 }
                metrics { name: "train/micro_fscore" float_value: 0.38181818 }
                metrics { name: "train/micro_accuracy" float_value: 0.375 }
              )pb"));
}

}  // namespace
}  // namespace subako_nlp::evaluation
