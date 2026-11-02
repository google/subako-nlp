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

#ifndef SUBAKO_NLP_TEXT_LATTICE_AMBIGUITY_CALCULATOR_H_
#define SUBAKO_NLP_TEXT_LATTICE_AMBIGUITY_CALCULATOR_H_

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/attributes.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_set.h"
#include "gloop/util/gtl/iterator_range.h"
#include "subako_nlp/text_lattice/cut_points.h"
#include "subako_nlp/text_lattice/text_lattice.h"

namespace subako_nlp {

// Calculates the ambiguity at each index in the lattice.
// An ambiguity value of 0 means there are no valid paths through this point.
// An ambiguity value of 1 means this index is unambiguous.
template <typename LatticeT>
std::vector<int> Ambiguity(const LatticeT& lattice);

// Computes ambiguous spans based on cut points in the lattice.
// Yields pairs of [begin, end] where every index in the range has more than
// 1 allowed node.
// For a lattice with zero or 1 valid paths, the returned vector is empty.
template <typename LatticeT>
class AmbiguousSpansIterator {
  using NodeT = typename LatticeT::value_type;

 public:
  using iterator_category = std::forward_iterator_tag;
  using value_type = std::pair<uint_fast32_t, uint_fast32_t>;
  using difference_type = int;
  using pointer = const value_type*;
  using reference = const value_type&;

  AmbiguousSpansIterator() = default;

  static AmbiguousSpansIterator begin(CutPointsIterator<LatticeT>&& it) {
    AmbiguousSpansIterator result{std::move(it)};
    result.InitBegin();
    return result;
  }

  static AmbiguousSpansIterator end(CutPointsIterator<LatticeT>&& it) {
    return AmbiguousSpansIterator{std::move(it)};
  }

  [[maybe_unused]] pointer operator->() const { return &value_; }
  reference operator*() const { return value_; }

  bool operator==(const AmbiguousSpansIterator& other) const {
    return it_ == other.it_;
  }
  [[maybe_unused]] bool operator!=(const AmbiguousSpansIterator& other) const {
    return !(*this == other);
  }
  AmbiguousSpansIterator<LatticeT>& operator++() {
    do {
      ++it_;
      value_.first = value_.second;
      value_.second = *it_;
      if (IsAmbiguous()) break;
    } while (!it_.AtEnd());
    return *this;
  }

  [[maybe_unused]] AmbiguousSpansIterator<LatticeT> operator++(int) {
    auto copy = *this;
    ++(*this);
    return copy;
  }

 private:
  explicit AmbiguousSpansIterator(CutPointsIterator<LatticeT>&& it)
      : it_(std::move(it)) {}

  void InitBegin() {
    value_.first = *it_;
    ++it_;
    if (it_.AtEnd()) return;
    value_.second = *it_;
    if (!IsAmbiguous()) ++(*this);
  }

  [[nodiscard]] bool IsAmbiguous() const {
    // Ambiguous if there are at least 2 reachable nodes starting at this index.
    if (it_.ignore_nodes() == nullptr) {
      return it_.lattice().begin_nodes(value_.first).size() > 1;
    }
    bool has_node = false;
    for (const NodeT* node : it_.lattice().begin_nodes(value_.first)) {
      if (it_.ignore_nodes()->contains(node)) continue;
      if (has_node) return true;
      has_node = true;
    }
    return false;
  }

  CutPointsIterator<LatticeT> it_;
  std::pair<uint_fast32_t, uint_fast32_t> value_;
};

// See `AmbiguousSpansIterator`.
template <typename LatticeT>
gtl::iterator_range<AmbiguousSpansIterator<LatticeT>> AmbiguousSpansRange(
    const LatticeT& lattice,
    const absl::flat_hash_set<
        const typename LatticeT::value_type*>* absl_nullable unreachable_nodes
        ABSL_ATTRIBUTE_LIFETIME_BOUND) {
  auto cut_points = CutPointsRange(lattice, unreachable_nodes);
  return gtl::iterator_range<AmbiguousSpansIterator<LatticeT>>(
      AmbiguousSpansIterator<LatticeT>::begin(cut_points.begin()),
      AmbiguousSpansIterator<LatticeT>::end(cut_points.end()));
}

// See `AmbiguousSpansIterator`.
template <typename LatticeT>
std::vector<std::pair<uint_fast32_t, uint_fast32_t>> AmbiguousSpans(
    const LatticeT& lattice) {
  const absl::flat_hash_set<const typename LatticeT::value_type*>
      unreachable_nodes = UnreachableNodes(lattice);
  std::vector<std::pair<uint_fast32_t, uint_fast32_t>> result;
  for (const auto& pair : AmbiguousSpansRange(lattice, &unreachable_nodes)) {
    result.push_back(pair);
  }
  return result;
}

// Computes the set of spans which aren't populated by any node.
// This is different from being unreachable, because we count covering from all
// nodes even if they aren't part of a path.
template <typename LatticeT>
std::vector<std::pair<uint_fast32_t, uint_fast32_t>> UncoveredSpans(
    const LatticeT& lattice);

template <typename LatticeT>
std::vector<int> Ambiguity(const LatticeT& lattice) {
  using NodeT = typename LatticeT::value_type;
  // Figure out which nodes to exclude from this count.
  const absl::flat_hash_set<const NodeT*> unreachable_nodes =
      UnreachableNodes(lattice);

  int instantaneous_ambiguity = 0;
  std::vector<int> per_character_ambiguity;
  per_character_ambiguity.reserve(lattice.size());

  for (int i = 0; i < lattice.size(); i++) {
    // Add 1 for each node that starts at this index
    instantaneous_ambiguity +=
        absl::c_count_if(lattice.begin_nodes(i),
                         [&lattice, &unreachable_nodes](const NodeT* node) {
                           return !unreachable_nodes.contains(node) &&
                                  node != lattice.eos_node();
                         });

    // Subtract 1 for each node that ends at this index
    instantaneous_ambiguity -=
        absl::c_count_if(lattice.end_nodes(i),
                         [&lattice, &unreachable_nodes](const NodeT* node) {
                           return !unreachable_nodes.contains(node) &&
                                  node != lattice.bos_node();
                         });

    per_character_ambiguity.push_back(instantaneous_ambiguity);
  }
  return per_character_ambiguity;
}

template <typename LatticeT>
std::vector<std::pair<uint_fast32_t, uint_fast32_t>> UncoveredSpans(
    const LatticeT& lattice) {
  std::vector<bool> covered(lattice.size(), false);
  for (uint_fast32_t begin = 0, n = lattice.size(); begin < n; ++begin) {
    uint_fast32_t max_end = begin;
    for (const auto* node : lattice.begin_nodes(begin)) {
      if (node->end() > max_end) max_end = node->end();
    }
    std::fill(covered.begin() + begin, covered.begin() + max_end, true);
  }

  std::vector<std::pair<uint_fast32_t, uint_fast32_t>> unreachable_spans;
  bool in_unreachable_span = false;
  uint_fast32_t current_span_begin = 0;
  for (uint_fast32_t i = 0, n = covered.size(); i < n; ++i) {
    if (!covered[i] && !in_unreachable_span) {
      in_unreachable_span = true;
      current_span_begin = i;
    } else if (covered[i] && in_unreachable_span) {
      in_unreachable_span = false;
      unreachable_spans.emplace_back(current_span_begin, i);
    }
  }

  if (in_unreachable_span) {
    unreachable_spans.emplace_back(current_span_begin, covered.size());
  }

  return unreachable_spans;
}

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_TEXT_LATTICE_AMBIGUITY_CALCULATOR_H_
