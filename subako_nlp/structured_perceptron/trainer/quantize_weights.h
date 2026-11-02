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

#ifndef SUBAKO_NLP_STRUCTURED_PERCEPTRON_TRAINER_QUANTIZE_WEIGHTS_H_
#define SUBAKO_NLP_STRUCTURED_PERCEPTRON_TRAINER_QUANTIZE_WEIGHTS_H_

#include <cstdint>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"

namespace subako_nlp::quantization {

enum class QuantizationType {
  NONE = 0,     // No quantization.
  FIXED8 = 1,   // quantized to uint8
  FIXED16 = 2,  // quantized to uint16
};

bool AbslParseFlag(absl::string_view text, QuantizationType* result,
                   std::string* error);
std::string AbslUnparseFlag(QuantizationType task_type);

// Performs Vector Quantization using 1D k-means++ algorithm.
// https://en.wikipedia.org/wiki/K-means%2B%2B
// codeboook->size() will be at most 256 (FIXED8) or 65536 (FIXED16).
// Quantized value of weights[i] is encoded as codebook[index[i]].
// index[i] <= 255 or 65535. So the caller can store them
// with fewer bits.
absl::Status Quantize(absl::Span<const float> weights, QuantizationType type,
                      std::vector<std::uint32_t>* index,
                      std::vector<float>* codebook);

}  // namespace subako_nlp::quantization

#endif  // SUBAKO_NLP_STRUCTURED_PERCEPTRON_TRAINER_QUANTIZE_WEIGHTS_H_
