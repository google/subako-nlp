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

#ifndef SUBAKO_NLP_MAXENT_MAXENT_FEATURE_H_
#define SUBAKO_NLP_MAXENT_MAXENT_FEATURE_H_

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <ostream>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/overload.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "gloop/util/hash/hash.h"

namespace subako_nlp {

// A part of a cross feature.
class MaxEntFeaturePart {
 public:
  MaxEntFeaturePart(absl::string_view type, absl::string_view value)
      : type_ptr_(type.data()),
        value_ptr_(value.data()),
        type_size_(type.size()),
        value_size_(value.size()) {}

  absl::string_view type() const {
    return absl::string_view(type_ptr_, type_size_);
  }
  absl::string_view value() const {
    return absl::string_view(value_ptr_, value_size_);
  }

  bool operator==(const MaxEntFeaturePart& other) const {
    return this->type() == other.type() && this->value() == other.value();
  }

  [[maybe_unused]] bool operator!=(const MaxEntFeaturePart& other) const {
    return !(*this == other);
  }

  explicit operator std::string() const {
    return absl::StrCat(this->type(), ":", this->value());
  }

 private:
  const char* type_ptr_;
  const char* value_ptr_;
  uint32_t type_size_;
  uint32_t value_size_;
};

// A hash function for MaxEntFeaturePart.
// `std::hash` specialization is forbidden by the style guide.
// https://google.github.io/styleguide/cppguide.html#std_hash
struct MaxEntFeaturePartHasher {
  size_t operator()(const MaxEntFeaturePart& maxent_feature_part) const {
    return ::util_hash::Hash(maxent_feature_part.type(),
                             maxent_feature_part.value());
  }
  static const MaxEntFeaturePartHasher kInstance;
};

// A feature tuple that contains an inlined vector of MaxEntFeatureParts.
// Has equality comparison and a string representation.
// A non-cryptographic hash function is provided by MaxEntFeatureHasher.
//
// For tuples of size <= 2, this struct takes 56 bytes of memory on x64.
struct MaxEntFeature {
  static constexpr size_t kInlineMaxEntFeatureParts = 2;
  using PartsType =
      absl::InlinedVector<MaxEntFeaturePart, kInlineMaxEntFeatureParts>;
  PartsType parts;

  bool operator==(const MaxEntFeature& other) const {
    return this->parts == other.parts;
  }

  [[maybe_unused]] bool operator!=(const MaxEntFeature& other) const {
    return !(*this == other);
  }

  // Returns this feature's type as string, returning the types of its parts
  // joined by "_".
  std::string type() const {
    return absl::StrJoin(parts, "_",
                         [](std::string* out, const MaxEntFeaturePart& part) {
                           absl::StrAppend(out, part.type());
                         });
  }

  // The resulting string is guaranteed to be parseable to an equal struct by
  // `ParseMaxEntFeature`.
  explicit operator std::string() const {
    return absl::StrJoin(parts, "_",
                         [](std::string* out, const MaxEntFeaturePart& part) {
                           out->append(std::string(part));
                         });
  }

  friend ::std::ostream& operator<<(::std::ostream& output_stream,
                                    const MaxEntFeature& maxent_feature) {
    return output_stream << std::string(maxent_feature);
  }

  std::string debug_name() const {
    return absl::StrJoin(parts, " x ",
                         [](std::string* out, const MaxEntFeaturePart& part) {
                           absl::StrAppend(out, part.type());
                         });
  }

  std::string debug_value() const {
    return absl::StrJoin(parts, " x ",
                         [](std::string* out, const MaxEntFeaturePart& part) {
                           absl::StrAppend(out, part.value());
                         });
  }
};

// Constructs a feature from a list of {type, value} pairs.
[[maybe_unused]] MaxEntFeature MakeMaxEntFeature(
    std::initializer_list<std::pair<absl::string_view, absl::string_view>>
        init_parts);

// Constructs a cross-feature from the given list of features.
MaxEntFeature MakeMaxEntFeature(absl::Span<const MaxEntFeature> features);

// Like MaxEntFeature, but owns its parts' values.
struct OwnedMaxEntFeature {
  static constexpr size_t kInlineMaxEntFeatureParts = 2;
  absl::InlinedVector<std::string, kInlineMaxEntFeatureParts> part_types;
  absl::InlinedVector<std::string, kInlineMaxEntFeatureParts> part_values;

  OwnedMaxEntFeature() = default;

  // Constructs a feature from a list of {type, value} pairs.
  OwnedMaxEntFeature(
      std::initializer_list<std::pair<std::string, std::string>> init_parts);

  // Constructs a cross-feature from the given list of features.
  OwnedMaxEntFeature(std::initializer_list<const OwnedMaxEntFeature> features);

  explicit OwnedMaxEntFeature(const MaxEntFeature& feature)
      : part_types(feature.parts.size()), part_values(feature.parts.size()) {
    for (size_t i = 0; i < feature.parts.size(); ++i) {
      part_types[i] = std::string(feature.parts[i].type());
      part_values[i] = std::string(feature.parts[i].value());
    }
  }

  // Copy, move, assignment.
  OwnedMaxEntFeature(const OwnedMaxEntFeature& other) = default;
  OwnedMaxEntFeature(OwnedMaxEntFeature&& other) noexcept
      : part_types(std::move(other.part_types)),
        part_values(std::move(other.part_values)) {}
  OwnedMaxEntFeature& operator=(const OwnedMaxEntFeature& rhs) = default;
  OwnedMaxEntFeature& operator=(OwnedMaxEntFeature&& rhs) noexcept {
    part_types = std::move(rhs.part_types);
    part_values = std::move(rhs.part_values);
    return *this;
  }

  bool operator==(const OwnedMaxEntFeature& other) const {
    return this->part_types == other.part_types &&
           this->part_values == other.part_values;
  }

  [[maybe_unused]] bool operator!=(const OwnedMaxEntFeature& other) const {
    return !(*this == other);
  }

  std::string type() const { return absl::StrJoin(part_types, "_"); }

  // Returns this feature as a MaxEntFeature. This feature must outlive the
  // result.
  MaxEntFeature AsMaxEntFeature() const {
    MaxEntFeature result;
    result.parts.reserve(part_types.size());
    for (int i = 0; i < part_types.size(); ++i) {
      result.parts.push_back({part_types[i], part_values[i]});
    }
    return result;
  }

  // The resulting string is guaranteed to be parseable to an equal struct by
  // `ParseMaxEntFeature`.
  explicit operator std::string() const {
    std::string result;
    for (int i = 0; i < part_types.size(); ++i) {
      absl::StrAppend(&result, part_types[i], ":", part_values[i], "_");
    }
    if (!result.empty()) {
      result.pop_back();
    }
    return result;
  }

  friend ::std::ostream& operator<<(::std::ostream& output_stream,
                                    const OwnedMaxEntFeature& maxent_feature) {
    return output_stream << std::string(maxent_feature);
  }

  std::string debug_name() const { return absl::StrJoin(part_types, " x "); }

  std::string debug_value() const { return absl::StrJoin(part_values, " x "); }
};

using MaxEntFeatureVariant = std::variant<MaxEntFeature, OwnedMaxEntFeature>;

[[maybe_unused]] inline std::string GetFeatureType(
    const MaxEntFeatureVariant& feature_variant) {
  return std::visit(
      absl::Overload{
          [](const MaxEntFeature& feature) { return feature.type(); },
          [](const OwnedMaxEntFeature& feature) { return feature.type(); }},
      feature_variant);
}

[[maybe_unused]] inline std::string GetFeatureString(
    const MaxEntFeatureVariant& feature_variant) {
  return std::visit(absl::Overload{[](const MaxEntFeature& feature) {
                                     return std::string(feature);
                                   },
                                   [](const OwnedMaxEntFeature& feature) {
                                     return std::string(feature);
                                   }},
                    feature_variant);
}

// Returns the given feature variant as a MaxEntFeature. The given feature
// variant must outlive the result.
inline MaxEntFeature AsMaxEntFeature(
    const MaxEntFeatureVariant& feature_variant) {
  return std::visit(
      absl::Overload{[](const MaxEntFeature& feature) { return feature; },
                     [](const OwnedMaxEntFeature& feature) {
                       return feature.AsMaxEntFeature();
                     }},
      feature_variant);
}

// Overload for OwnedMaxEntFeature, because the Variant version would crash
// with `stack-use-after-scope` due to the temporary going out of scope.
inline MaxEntFeature AsMaxEntFeature(const OwnedMaxEntFeature& feature) {
  return feature.AsMaxEntFeature();
}

// A hash function for MaxEntFeature.
// `std::hash` specialization is forbidden by the style guide.
// https://google.github.io/styleguide/cppguide.html#std_hash
struct MaxEntFeatureHasher {
  size_t operator()(const MaxEntFeature& homograph_feature) const {
    return absl::c_accumulate(homograph_feature.parts, static_cast<size_t>(0),
                              [](size_t hash, const MaxEntFeaturePart& part) {
                                return ::util_hash::Hash(
                                    MaxEntFeaturePartHasher::kInstance(part),
                                    hash);
                              });
  }
};

// Constructs a `MaxEntFeature` from a given string representation.
// String representation examples:
// "WL1:hello"
// "WL2:hello_WL1:world"
absl::StatusOr<MaxEntFeature> ParseMaxEntFeature(absl::string_view input);

// Returns given features as MaxEntFeatures. The given vector must outlive the
// result.
std::vector<MaxEntFeature> AsMaxEntFeatures(
    absl::Span<const MaxEntFeatureVariant> feature_variants);
std::vector<MaxEntFeature> AsMaxEntFeatures(
    absl::Span<const OwnedMaxEntFeature> features);

// Disallow passing rvalues (temporaries) into `AsMaxEntFeatures` because
// the vector must outlive the result (in most cases).
//
// It would only be OK if all of the feature variants are unowned but this is
// rare.
std::vector<MaxEntFeature> AsMaxEntFeatures(
    std::vector<MaxEntFeatureVariant>&& feature_variants) = delete;
std::vector<MaxEntFeature> AsMaxEntFeatures(
    std::vector<OwnedMaxEntFeature>&& features) = delete;

inline std::vector<OwnedMaxEntFeature> ToOwnedMaxEntFeatures(
    absl::Span<const MaxEntFeature> features) {
  std::vector<OwnedMaxEntFeature> result;
  result.reserve(features.size());
  for (auto& feature : features) {
    result.emplace_back(feature);
  }
  return result;
}

inline std::vector<OwnedMaxEntFeature> ToOwnedMaxEntFeatures(
    absl::Span<const MaxEntFeatureVariant> features) {
  std::vector<OwnedMaxEntFeature> result;
  result.reserve(features.size());
  for (auto& feature_variant : features) {
    std::visit(absl::Overload{[&](const MaxEntFeature& feature) {
                                result.emplace_back(feature);
                              },
                              [&](const OwnedMaxEntFeature& feature) {
                                result.emplace_back(feature);
                              }},
               feature_variant);
  }
  return result;
}

// Returns a string representation of the bias feature.
inline void MaxEntClassifierBiasFeatureKey(std::size_t class_index,
                                           std::size_t num_classes,
                                           std::string* out) {
  // The bias feature is an empty string or the class index.
  out->clear();
  if (num_classes > 2) {
    absl::StrAppend(out, class_index, ":");
  }
}

// Returns a string representation of a classifier feature.
inline void MaxEntClassifierFeatureKey(const MaxEntFeature& feature,
                                       std::size_t class_index,
                                       std::size_t num_classes,
                                       std::string* out) {
  out->clear();
  if (num_classes <= 2) {
    out->append(std::string(feature));
  } else {
    absl::StrAppend(out, class_index, ":", std::string(feature));
  }
}

// Returns a string representation of a classifier feature.
inline void MaxEntClassifierFeatureKey(const OwnedMaxEntFeature& feature,
                                       std::size_t class_index,
                                       std::size_t num_classes,
                                       std::string* out) {
  out->clear();
  if (num_classes <= 2) {
    out->append(std::string(feature));
  } else {
    absl::StrAppend(out, class_index, ":", std::string(feature));
  }
}

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_MAXENT_MAXENT_FEATURE_H_
