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

#include "subako_nlp/maxent/training/maxent_trainer.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <ios>
#include <ostream>
#include <vector>

#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/types/span.h"
#include "gloop/util/gtl/unique_array.h"
#include "subako_nlp/maxent/maxent_classifier_debug_data.h"
#include "subako_nlp/structured_perceptron/feature.h"

namespace subako_nlp {

std::ostream& operator<<(std::ostream& out,
                         const MaxEntTrainingParams& params) {
  out.unsetf(std::ios::floatfield | std::ios::showpoint);
  out << std::setprecision(6) << "α=" << params.learning_rate
      << " β=" << params.beta << " λ₁=" << params.l1_regularization_strength
      << " λ₂=" << params.l2_regularization_strength << " stop_at_loss=(Δ≤"
      << params.stop_at_loss_delta << " or ratio≤" << params.stop_at_loss_ratio
      << ") fail_if_always_predicts_same_class=" << std::boolalpha
      << params.fail_if_always_predicts_same_class;
  return out;
}

namespace maxent {

namespace {

// Intermediate data for FTRL-Proximal classification MaxEnt training.
//
// Implementation follows the paper and is mostly equivalent to TensorFlow FTRL
// v2.
//
// Variable names follow the paper, corresponding TensorFlow implementation
// names are given in the comments.
//
// Paper:
// https://research.google.com/pubs/archive/41159.pdf
//
// TensorFlow implementation:
// https://github.com/tensorflow/tensorflow/blob/a67343d3925dddce0a812425501815a22931c1b3/tensorflow/core/kernels/training_ops.cc#L349
struct FtrlData {
  FloatFeatureWeightVector& w;  // `var` in TF.
  DenseFloatFeatureVector n;    // `accum` in TF
  DenseFloatFeatureVector z;    // `linear` in TF

  explicit FtrlData(FloatFeatureWeightVector& w) : w(w) {
    n.resize(w.size(), 0.0f);
    z.resize(w.size(), 0.0f);
  }
};

void softmax(absl::Span<const float> x, absl::Span<float> out) {
  CHECK_EQ(x.size(), out.size());
  if (x.empty()) return;
  float max = x[0];
  for (size_t i = 1; i < x.size(); i++) max = std::max(max, x[i]);
  float sum = 0.0f;
  for (int i = 0; i < out.size(); i++) {
    const float term = std::expf(x[i] - max);  // to prevent overflow
    out[i] = term;
    sum += term;
  }
  for (int i = 0; i < out.size(); i++) out[i] /= sum;
}

// Binary case: sigmoid(x) == softmax(x, 0)
float sigmoid(float x) {
  // Better precision than `1 / (1 + std::expf(-x))`.
  const float result = 1 / (1 + std::expf(-std::fabs(x)));
  return x >= 0 ? result : 1 - result;
}

// y_index - index of the oracle class
// p - output of the softmax layer
float cross_entropy_loss(std::size_t y_index, absl::Span<const float> p) {
  constexpr float kEps = 1e-6f;
  return -std::logf(std::fmax(p[y_index], kEps));
}

// Binary case, the second probability is 1 - p.
float cross_entropy_loss(float y, float p) {
  constexpr float kEps = 1e-6f;
  return -std::logf(y == 0 ? std::fmax(p, kEps) : std::fmax(1 - p, 1 - kEps));
}

// y_index - index of the oracle class
// p - probability distribution (output of softmax)
void cross_entropy_loss_gradient(std::size_t y_index, absl::Span<const float> p,
                                 absl::Span<float> out) {
  DCHECK_EQ(p.size(), out.size());
  for (std::size_t i = 0; i < p.size(); ++i) {
    out[i] = p[i] - (y_index == i ? 1 : 0);
  }
}

// Binary case: p - y.
float cross_entropy_loss_gradient(std::size_t y_index, float p) {
  return p - (y_index == 0 ? 1 : 0);
}

// Calculate the next weight from `z` and `n`.
// L₁ regularization is applied here (see paper).
float calc_w(float z, float n, const MaxEntTrainingParams& params) {
  const float sign = z < 0.0f ? -1.0f : 1.0f;
  const float l1 = params.l1_regularization_strength;
  if (z * sign <= l1) return 0.0f;
  return (sign * l1 - z) /
         (params.l2_regularization_strength +
          (params.beta + std::sqrt(n)) / params.learning_rate);
}

float calc_sigma(float n, float g_square, float alpha) {
  return (std::sqrt(n + g_square) - std::sqrt(n)) / alpha;
}

// Populates `p` with the output of the linear layer and updates the weights.
void FtrlPredictAndUpdateWeights(
    const maxent_internal::MaxEntHashedExample& example,
    const MaxEntTrainingParams& params, FtrlData* data, float* p,
    std::size_t dim) {
  auto& [w, z, n] = *data;
  std::fill(p, p + dim, 0.0f);
  for (size_t class_index = 0; class_index < example.features_per_class.size();
       ++class_index) {
    for (const auto i : example.features_per_class[class_index]) {
      float weight = calc_w(z[i], n[i], params);
      w[i] = weight;
      p[class_index] += weight;
    }
  }
}

void FtrlUpdate(float alpha, float g,
                absl::Span<const IndexedFloatFeature::IndexType> features,
                FtrlData& data) {
  auto& [w, z, n] = data;
  const float g_square = g * g;
  for (const auto i : features) {
    float n_i = n[i];
    z[i] += g - calc_sigma(n_i, g_square, alpha) * w[i];
    n[i] = n_i + g_square;
  }
}

bool ShouldStop(float loss, float prev_loss,
                const MaxEntTrainingParams& params) {
  return (loss <= prev_loss) &&
         (prev_loss - loss <= params.stop_at_loss_delta ||
          loss >= params.stop_at_loss_ratio * prev_loss);
}

maxent_internal::TrainLoopResult RunUntilConvergence(
    const MaxEntTrainingParams& params, std::function<float()> epoch_fn) {
  std::size_t num_epochs = 0;
  float current_loss = 0, prev_loss = 0;
  do {
    prev_loss = current_loss;
    current_loss = epoch_fn();
    ++num_epochs;
    if (params.log_every_n_epochs > 0 &&
        (num_epochs % params.log_every_n_epochs) == 0) {
      LOG(INFO) << "Epoch " << num_epochs << " loss=" << current_loss;
    }
  } while (!ShouldStop(current_loss, prev_loss, params));
  return {num_epochs, current_loss};
}

// Supports any number of classes.
// For binary classification, we use `TrainLoopBinary` instead.
maxent_internal::TrainLoopResult TrainLoopMultiClass(
    const MaxEntTrainingParams& params,
    absl::Span<const maxent_internal::MaxEntHashedExample> examples,
    std::size_t num_classes, FloatFeatureWeightVector& weights) {
  // Linear layer outputs. We interpret them as unnormalized log probabilities.
  auto logits_owned = gtl::MakeUniqueArray<float>(num_classes);
  absl::Span<float> logits = absl::MakeSpan(logits_owned);

  // Softmax layer outputs.
  auto probabilities_owned = gtl::MakeUniqueArray<float>(num_classes);
  absl::Span<float> probabilities = absl::MakeSpan(probabilities_owned);

  // Gradient of loss w.r.t logits.
  auto loss_gradient_owned = gtl::MakeUniqueArray<float>(num_classes);
  absl::Span<float> loss_gradient = absl::MakeSpan(loss_gradient_owned);

  FtrlData data{weights};
  return RunUntilConvergence(
      params, [&, examples, logits, probabilities, loss_gradient]() {
        float loss = 0.0f;
        for (const maxent_internal::MaxEntHashedExample& example : examples) {
          FtrlPredictAndUpdateWeights(example, params, &data, logits.data(),
                                      num_classes);
          softmax(logits, probabilities);
          cross_entropy_loss_gradient(example.class_index, probabilities,
                                      loss_gradient);
          for (std::size_t class_index = 0;
               class_index < example.features_per_class.size(); ++class_index) {
            FtrlUpdate(params.learning_rate, loss_gradient[class_index],
                       example.features_per_class[class_index], data);
          }
          loss += cross_entropy_loss(example.class_index, probabilities);
        }
        return loss;
      });
}

// Optimized for binary classification.
maxent_internal::TrainLoopResult TrainLoopBinary(
    const MaxEntTrainingParams& params,
    absl::Span<const maxent_internal::MaxEntHashedExample> examples,
    FloatFeatureWeightVector& weights) {
  FtrlData data{weights};
  return RunUntilConvergence(params, [&, examples]() {
    float loss = 0.0f;
    for (const auto& example : examples) {
      float logit;
      FtrlPredictAndUpdateWeights(example, params, &data, &logit, 1);
      const float probability = sigmoid(logit);
      const float loss_gradient =
          cross_entropy_loss_gradient(example.class_index, probability);
      FtrlUpdate(params.learning_rate, loss_gradient,
                 example.features_per_class[0], data);
      loss += cross_entropy_loss(example.class_index, probability);
    }
    return loss;
  });
}

}  // namespace

namespace maxent_internal {

TrainLoopResult TrainLoop(const MaxEntTrainingParams& params,
                          absl::Span<const MaxEntHashedExample> examples,
                          std::size_t num_classes,
                          FloatFeatureWeightVector& weights) {
  if (num_classes > 2) {
    return TrainLoopMultiClass(params, examples, num_classes, weights);
  } else {
    return TrainLoopBinary(params, examples, weights);
  }
}

bool AlwaysPredictsTheSameClass(const TrainingResult& result) {
  if (result.num_nonzero_weights() == 0) return true;

  // If there are more than 2 classes, check if we have weights for more than
  // one class.
  std::int32_t nonzero_class = -1;
  if (result.num_classes() > 2) {
    for (const auto& debug_features : result.debug_features) {
      for (const auto& debug_feature : debug_features) {
        if (nonzero_class == -1) {
          nonzero_class = debug_feature.class_index;
          continue;
        }
        if (nonzero_class != debug_feature.class_index) return false;
      }
    }
  } else {
    nonzero_class = 0;
  }

  // We only have weights for one class, check if they all have the same sign.
  int sign = 0;
  for (const auto w : *result.features_and_weights()
                           .weights_as_FeatureWeightsFloats()
                           ->weights()) {
    const int w_sign = w >= 0 ? 1 : -1;
    if (sign == 0) {
      sign = w_sign;
    } else if (sign != w_sign) {
      return false;
    }
  }
  return true;
}

}  // namespace maxent_internal

}  // namespace maxent
}  // namespace subako_nlp
