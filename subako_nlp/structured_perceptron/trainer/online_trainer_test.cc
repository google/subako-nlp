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

#include "subako_nlp/structured_perceptron/trainer/online_trainer.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include "absl/flags/flag.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/structured_perceptron/feature.h"
#include "subako_nlp/structured_perceptron/trainer/instance.h"
#include "subako_nlp/structured_perceptron/trainer/optimizer.h"
#include "subako_nlp/structured_perceptron/trainer/optimizer_from_params.h"
#include "subako_nlp/structured_perceptron/trainer/optimizer_params.pb.h"

// Hyperparameters for the Iris-setosa classifier.
// AROW + FOBOS:
ABSL_FLAG(float, arow_fobos_r, 2.0, "");
ABSL_FLAG(float, arow_fobos_c, 0.1, "");

namespace subako_nlp {
namespace {

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// Decoder for binary classification.
class TestInstance : public InstanceInterface {
 public:
  TestInstance() = default;
  TestInstance(float y, absl::Span<const float> x) : y_(y) {
    CHECK(y_ == 1.0 || y_ == 0.0);
    CHECK(!x.empty());
    x_.push_back({0, -1.0});
    for (IndexedFloatFeature::IndexType i = 0; i < x.size(); ++i)
      x_.push_back({i + 1, -x[i]});
  }

  InstanceInterface::Result Decode(
      const FloatFeatureWeightVector& weight_vector) override {
    const float p = sigmoid(x_ * weight_vector);
    result_.gradient = (p - y_) * x_;
    result_.cmatrix.Clear();
    if (y_ == 1.0f) {
      result_.loss = -std::log(p);
      if (p >= 0.5) {
        result_.cmatrix.set_true_positive(1);
        result_.cmatrix.set_exact(1);
      } else {
        result_.cmatrix.set_false_negative(1);
      }
    } else {
      result_.loss = -std::log(1 - p);
      if (p >= 0.5) {
        result_.cmatrix.set_false_positive(1);
      } else {
        result_.cmatrix.set_true_negative(1);
        result_.cmatrix.set_exact(1);
      }
    }
    return result_;
  }

 private:
  float y_;
  IndexedFloatFeatureVector x_;
  InstanceInterface::Result result_;
};
}  // namespace

TEST(OnlineTrainerTest, InstanceResultTest) {
  InstanceInterface::Result result;
  result.loss = 1.0;
  result.gradient.push_back({1, 1});
  result.cmatrix.set_exact(2);

  result.Clear();
  EXPECT_EQ(0.0, result.loss);
  EXPECT_TRUE(result.gradient.empty());
  EXPECT_EQ(0, result.cmatrix.exact());
}

TEST(OnlineTrainerTest, BasicTest) {
  OnlineTrainer trainer;
  ABSL_EXPECT_OK(trainer.Add(std::make_unique<TestInstance>()));
  ABSL_EXPECT_OK(trainer.Add(std::make_unique<TestInstance>()));
}

struct IrisExample {
  std::array<float, 4> xs;
  std::string y;
};

const std::vector<IrisExample>& IrisDataset() {
  static const std::vector<IrisExample>* const kDataset = []() {
    auto result = new std::vector<IrisExample>();
    std::ifstream file(
        "subako_nlp/structured_perceptron/trainer/testdata/iris.data");
    CHECK(file.is_open());
    for (std::string line; std::getline(file, line);) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.empty()) continue;
      result->emplace_back();
      auto& example = result->back();
      const std::vector<absl::string_view> fields = absl::StrSplit(line, ',');
      CHECK_EQ(5, fields.size());
      for (std::size_t i = 0; i < 4; ++i) {
        float value;
        CHECK(absl::SimpleAtof(fields[i], &value));
        example.xs[i] = value;
      }
      example.y = std::string(fields[4]);
    }
    return result;
  }();
  return *kDataset;
}

// Binary classifier for the Iris-setosa class, which is linearly separable
// from the other classes.
std::unique_ptr<TestInstance> IrisSetosaClassifierTestInstance(
    const IrisExample& example) {
  std::vector<float> xs(example.xs.begin(), example.xs.end());
  return std::make_unique<TestInstance>(example.y == "Iris-setosa" ? 1.0f : 0,
                                        xs);
}

void IrisSetosaClassifierTestInstance(OnlineTrainer* trainer) {
  std::size_t num_instances = 0;
  for (const auto& iris_example : IrisDataset()) {
    auto instance = IrisSetosaClassifierTestInstance(iris_example);
    if (num_instances++ % 5 == 0) {
      CHECK_OK(trainer->AddTest(std::move(instance)));
    } else {
      CHECK_OK(trainer->Add(std::move(instance)));
    }
  }
}

TEST(OnlineTrainerTest, EndToEndArowFobos) {
  OptimizerParamsProto optimizer_params;
  optimizer_params.mutable_arow_fobos()->set_r(
      absl::GetFlag(FLAGS_arow_fobos_r));
  optimizer_params.mutable_arow_fobos()->set_c(
      absl::GetFlag(FLAGS_arow_fobos_c));
  ABSL_ASSERT_OK_AND_ASSIGN(auto optimizer,
                            OptimizerFromParams(optimizer_params));

  OnlineTrainer trainer;
  IrisSetosaClassifierTestInstance(&trainer);

  FloatFeatureWeightVector wvec;
  float accuracy;
  ABSL_EXPECT_OK(trainer.Train(optimizer.get(), &wvec, &accuracy));

  EXPECT_EQ(5, wvec.size());
  LOG(INFO) << "wvec=" << wvec.ToString();

  // TODO: Investigate why this fails to produce a good classifier.
  // EXPECT_EQ(1.0, accuracy);
  // EXPECT_THAT(wvec, ::testing::Contains(0.0f));
}

namespace {

// Fake optimizer that increments weights[0] by 1 on each update so test
// instances can observe the exact training step deterministically.
class StepOptimizer : public OptimizerInterface {
 public:
  absl::Status Optimize(
      const std::vector<std::unique_ptr<InstanceInterface>>& xs,
      const InstanceInterface::Result& result,
      FloatFeatureWeightVector* weights, float* sum_loss) override {
    weights->MaybeExpand(0, 0.0f);
    (*weights)[0] += 1.0f;
    *sum_loss += result.loss;
    return absl::OkStatus();
  }

 protected:
  void PrintDebugString(std::ostream& os) const override {
    os << "StepOptimizer";
  }
};

class ConstantLossInstance : public InstanceInterface {
 public:
  explicit ConstantLossInstance(int& decode_count)
      : decode_count_(decode_count) {}

  Result Decode(const FloatFeatureWeightVector& weight_vector) override {
    ++decode_count_;
    Result result;
    result.loss = 1.0f;
    result.cmatrix.set_false_negative(1);
    return result;
  }

 private:
  int& decode_count_;
};

// Test instance whose accuracy is a deterministic function of weights[0]
// (0 at INIT, 1 after epoch 0, 2 after epoch 1, ...).
class ScriptedAccuracyInstance : public InstanceInterface {
 public:
  explicit ScriptedAccuracyInstance(std::function<int(int)> tp_for_step)
      : tp_for_step_(std::move(tp_for_step)) {}

  Result Decode(const FloatFeatureWeightVector& weight_vector) override {
    const int step = weight_vector.empty()
                         ? 0
                         : static_cast<int>(std::lround(weight_vector[0]));
    const int tp = tp_for_step_(step);
    Result result;
    result.cmatrix.set_true_positive(tp);
    result.cmatrix.set_false_positive(100 - tp);
    return result;
  }

 private:
  std::function<int(int)> tp_for_step_;
};

}  // namespace

TEST(OnlineTrainerTest, MaxEpochsLimitsIterations) {
  int train_decodes = 0;
  OnlineTrainer trainer;
  ABSL_ASSERT_OK(
      trainer.Add(std::make_unique<ConstantLossInstance>(train_decodes)));
  ABSL_ASSERT_OK(trainer.AddTest(std::make_unique<ScriptedAccuracyInstance>(
      [](int step) { return step; })));

  StepOptimizer optimizer;
  FloatFeatureWeightVector weights;
  weights.push_back(0.0f);
  float best_accuracy = -1.0f;
  ABSL_ASSERT_OK(
      trainer.Train(&optimizer, &weights, &best_accuracy,
                    OnlineTrainer::TrainOptions{.max_epochs = 4,
                                                .best_tolerant_epochs = 10}));

  EXPECT_EQ(train_decodes, 4);
  EXPECT_FLOAT_EQ(weights[0], 4.0f);
  EXPECT_FLOAT_EQ(best_accuracy, 0.04f);
}

TEST(OnlineTrainerTest, BestTolerantEpochsControlsEarlyStopping) {
  // Accuracy rises on epoch 0 (step 1: 50%), plateaus for 4 epochs
  // (steps 2..5: 50%), then improves on epoch 5 (step 6: 90%) before dropping.
  auto plateau_then_improve = [](int step) {
    if (step == 0) return 20;
    if (step >= 1 && step <= 5) return 50;
    if (step == 6) return 90;
    return 50;
  };

  {
    int train_decodes = 0;
    OnlineTrainer trainer;
    ABSL_ASSERT_OK(
        trainer.Add(std::make_unique<ConstantLossInstance>(train_decodes)));
    ABSL_ASSERT_OK(trainer.AddTest(
        std::make_unique<ScriptedAccuracyInstance>(plateau_then_improve)));

    StepOptimizer optimizer;
    FloatFeatureWeightVector weights;
    weights.push_back(0.0f);
    float best_accuracy = -1.0f;
    ABSL_ASSERT_OK(
        trainer.Train(&optimizer, &weights, &best_accuracy,
                      OnlineTrainer::TrainOptions{.max_epochs = 20,
                                                  .best_tolerant_epochs = 3}));

    // Epoch 0 improves (step 1), epochs 1-3 stall -> stops after 4 epochs.
    EXPECT_EQ(train_decodes, 4);
    EXPECT_FLOAT_EQ(weights[0], 1.0f);
    EXPECT_FLOAT_EQ(best_accuracy, 0.50f);
  }

  {
    int train_decodes = 0;
    OnlineTrainer trainer;
    ABSL_ASSERT_OK(
        trainer.Add(std::make_unique<ConstantLossInstance>(train_decodes)));
    ABSL_ASSERT_OK(trainer.AddTest(
        std::make_unique<ScriptedAccuracyInstance>(plateau_then_improve)));

    StepOptimizer optimizer;
    FloatFeatureWeightVector weights;
    weights.push_back(0.0f);
    float best_accuracy = -1.0f;
    ABSL_ASSERT_OK(
        trainer.Train(&optimizer, &weights, &best_accuracy,
                      OnlineTrainer::TrainOptions{.max_epochs = 20,
                                                  .best_tolerant_epochs = 5}));

    // Survives 4 stale epochs (epochs 1-4), hits 90% on epoch 5 (step 6),
    // then stalls for 5 epochs (epochs 6-10) -> stops after 11 epochs.
    EXPECT_EQ(train_decodes, 11);
    EXPECT_FLOAT_EQ(weights[0], 6.0f);
    EXPECT_FLOAT_EQ(best_accuracy, 0.90f);
  }
}

TEST(OnlineTrainerTest, MaxEpochsOneRestoresInitialWeightsOnImmediateStop) {
  int train_decodes = 0;
  OnlineTrainer trainer;
  ABSL_ASSERT_OK(
      trainer.Add(std::make_unique<ConstantLossInstance>(train_decodes)));
  ABSL_ASSERT_OK(trainer.AddTest(std::make_unique<ScriptedAccuracyInstance>(
      [](int step) { return step == 0 ? 80 : 20; })));

  StepOptimizer optimizer;
  FloatFeatureWeightVector weights;
  weights.push_back(0.0f);
  float best_accuracy = -1.0f;
  ABSL_ASSERT_OK(trainer.Train(
      &optimizer, &weights, &best_accuracy,
      OnlineTrainer::TrainOptions{.max_epochs = 1, .best_tolerant_epochs = 1}));

  EXPECT_EQ(train_decodes, 1);
  EXPECT_FLOAT_EQ(weights[0], 0.0f);
  EXPECT_FLOAT_EQ(best_accuracy, 0.80f);
}

TEST(OnlineTrainerTest, InvalidTrainOptionsReturnError) {
  int train_decodes = 0;
  OnlineTrainer trainer;
  ABSL_ASSERT_OK(
      trainer.Add(std::make_unique<ConstantLossInstance>(train_decodes)));

  StepOptimizer optimizer;
  FloatFeatureWeightVector weights;
  weights.push_back(0.0f);

  EXPECT_FALSE(trainer
                   .Train(&optimizer, &weights, nullptr,
                          OnlineTrainer::TrainOptions{.max_epochs = 0})
                   .ok());
  EXPECT_FALSE(trainer
                   .Train(&optimizer, &weights, nullptr,
                          OnlineTrainer::TrainOptions{.max_epochs = -1})
                   .ok());
  EXPECT_FALSE(
      trainer
          .Train(&optimizer, &weights, nullptr,
                 OnlineTrainer::TrainOptions{.best_tolerant_epochs = 0})
          .ok());
  EXPECT_FALSE(
      trainer
          .Train(&optimizer, &weights, nullptr,
                 OnlineTrainer::TrainOptions{.best_tolerant_epochs = -1})
          .ok());
}

}  // namespace subako_nlp
