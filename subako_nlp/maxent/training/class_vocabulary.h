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

#ifndef SUBAKO_NLP_MAXENT_TRAINING_CLASS_VOCABULARY_H_
#define SUBAKO_NLP_MAXENT_TRAINING_CLASS_VOCABULARY_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

#include "absl/container/flat_hash_map.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "subako_nlp/maxent/maxent_example.h"

namespace subako_nlp::maxent {

struct Vocabularies;
class ClassVocabularyBuilder;

// A bidirectional mapping from string class labels to indices.
class ClassVocabulary {
 public:
  // Assumes that the class exists.
  std::uint32_t get(absl::string_view key) const {
    return mapping_.find(key)->second;
  }

  // Assumes that the class exists.
  absl::string_view get(std::uint32_t key) const {
    return inverse_.find(key)->second;
  }

  std::size_t num_classes() const { return mapping_.size(); }

 private:
  void Add(absl::string_view key) { mapping_.emplace(key, mapping_.size()); }

  void Build() {
    inverse_.reserve(mapping_.size());
    for (const auto& [key, value] : mapping_) {
      inverse_.emplace(value, key);
    }
  }

  // We use strings instead of string views for both maps
  // so to have copy and move produce correct results.
  absl::flat_hash_map<std::string, std::uint32_t> mapping_;
  absl::flat_hash_map<std::uint32_t, std::string> inverse_;

  friend struct Vocabularies;
  friend class ClassVocabularyBuilder;
};

class ClassVocabularyBuilder {
 public:
  void Add(absl::string_view key) {
    if (key.empty()) return;
    result_.Add(key);
  }

  ClassVocabulary&& Build() && {
    result_.Build();
    return std::move(result_);
  }

 private:
  ClassVocabulary result_;
};

template <typename Container>
ClassVocabulary BuildClassVocabulary(
    Container&& examples, absl::Span<const std::string> class_order = {}) {
  ClassVocabularyBuilder result_builder;
  for (const std::string& class_name : class_order)
    result_builder.Add(class_name);
  for (const MaxEntExample& example : examples)
    result_builder.Add(example.label);
  return std::move(result_builder).Build();
}

}  // namespace subako_nlp::maxent

#endif  // SUBAKO_NLP_MAXENT_TRAINING_CLASS_VOCABULARY_H_
