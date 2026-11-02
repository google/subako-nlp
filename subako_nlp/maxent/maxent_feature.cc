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

#include "subako_nlp/maxent/maxent_feature.h"

#include <cstddef>
#include <initializer_list>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"

namespace subako_nlp {

absl::StatusOr<MaxEntFeature> ParseMaxEntFeature(absl::string_view input) {
  MaxEntFeature result;
  constexpr auto npos = decltype(input)::npos;
  size_t value_start = 0;
  absl::string_view feature_type;
  size_t prev_colon = npos, colon;
  for (prev_colon = npos;; prev_colon = colon) {
    colon = input.find(':', prev_colon + 1);
    if (colon == npos) {
      break;
    }
    if (feature_type.empty()) {
      // ":" is a feature type-value separator (first feature part).
      feature_type = input.substr(value_start, colon - value_start);
      value_start = colon + 1;
    } else {
      auto last_underscore =
          input.substr(prev_colon + 1, colon - prev_colon - 1).rfind('_');
      if (last_underscore != npos) {
        // ":" is a feature type-value separator for the next feature.
        last_underscore += prev_colon + 1;
        result.parts.push_back(
            {feature_type,
             input.substr(value_start, last_underscore - value_start)});
        feature_type =
            input.substr(last_underscore + 1, colon - last_underscore - 1);
        value_start = colon + 1;
      }
      // Otherwise, ":" is part of the value, do not advance `value_start`.
    }
  }
  if (feature_type.empty()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Missing feature type in [", input, "]"));
  }
  if (prev_colon == npos) {
    return absl::InvalidArgumentError(
        absl::StrCat("Missing feature value in [", input, "]"));
  }
  result.parts.push_back({feature_type, input.substr(value_start)});
  return result;
}

// Constructs a feature from a list of {type, value} pairs.
MaxEntFeature MakeMaxEntFeature(
    std::initializer_list<std::pair<absl::string_view, absl::string_view>>
        init_parts) {
  MaxEntFeature result;
  result.parts.reserve(init_parts.size());
  for (auto& part : init_parts) {
    result.parts.push_back(MaxEntFeaturePart{part.first, part.second});
  }
  return result;
}

// Constructs a cross-feature from the given list of features.
MaxEntFeature MakeMaxEntFeature(absl::Span<const MaxEntFeature> features) {
  size_t num_parts = absl::c_accumulate(
      features, 0, [](size_t sum, const MaxEntFeature& feature) {
        return sum + feature.parts.size();
      });
  MaxEntFeature result;
  result.parts.reserve(num_parts);
  for (const auto& feature : features) {
    absl::c_copy(feature.parts, std::back_inserter(result.parts));
  }
  return result;
}

const MaxEntFeaturePartHasher MaxEntFeaturePartHasher::kInstance = {};

OwnedMaxEntFeature::OwnedMaxEntFeature(
    std::initializer_list<std::pair<std::string, std::string>> init_parts) {
  part_types.reserve(init_parts.size());
  part_values.reserve(init_parts.size());
  for (const auto& part : init_parts) {
    part_types.push_back(part.first);
    part_values.push_back(part.second);
  }
}

OwnedMaxEntFeature::OwnedMaxEntFeature(
    std::initializer_list<const OwnedMaxEntFeature> features) {
  size_t num_parts = absl::c_accumulate(
      features, 0, [](size_t sum, const OwnedMaxEntFeature& feature) {
        return sum + feature.part_types.size();
      });
  part_values.reserve(num_parts);
  part_types.reserve(num_parts);
  for (const auto& feature : features) {
    absl::c_copy(feature.part_types, std::back_inserter(part_types));
    absl::c_copy(feature.part_values, std::back_inserter(part_values));
  }
}

std::vector<MaxEntFeature> AsMaxEntFeatures(
    absl::Span<const MaxEntFeatureVariant> feature_variants) {
  std::vector<MaxEntFeature> result;
  result.reserve(feature_variants.size());
  for (const auto& feature_variant : feature_variants) {
    result.push_back(AsMaxEntFeature(feature_variant));
  }
  return result;
}

std::vector<MaxEntFeature> AsMaxEntFeatures(
    absl::Span<const OwnedMaxEntFeature> features) {
  std::vector<MaxEntFeature> result;
  result.reserve(features.size());
  for (const auto& feature : features) {
    result.push_back(AsMaxEntFeature(feature));
  }
  return result;
}

}  // namespace subako_nlp
