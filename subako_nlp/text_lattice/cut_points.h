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

#ifndef SUBAKO_NLP_TEXT_LATTICE_CUT_POINTS_H_
#define SUBAKO_NLP_TEXT_LATTICE_CUT_POINTS_H_

#include <concepts>
#include <cstdint>
#include <iterator>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/base/nullability.h"
#include "absl/base/optimization.h"
#include "absl/container/flat_hash_set.h"
#include "gloop/util/gtl/iterator_range.h"
#include "subako_nlp/text_lattice/nodes_array_iterator.h"
#include "subako_nlp/text_lattice/text_lattice.h"

namespace subako_nlp {

// Yields positions in the lattice that are not inside of any nodes
// ("cut points", aka "articulation points") and are fully connected.
//
// Dividing the lattice on cut points yields non-overlapping spans.
//
// Always begins with `0` and ends with `lattice.size()`.
// For an empty lattice, yields a single `0`.
//
// If `ignore_nodes` set is provided, then nodes in that set are ignored when
// calculating cut points. Pass `UnreachableNodes(lattice)` to ignore
// unreachable nodes.
//
// Time complexity: O(node count) + O(code point count).
// This algorithm uses constant memory.
template <typename LatticeT>
  requires std::derived_from<LatticeT,
                             ReadOnlyTextLattice<typename LatticeT::value_type>>
class CutPointsIterator {
  using NodeT = typename LatticeT::value_type;

 public:
  using iterator_category = std::forward_iterator_tag;
  using value_type = uint_fast32_t;
  using difference_type = int;
  using pointer = const uint_fast32_t*;
  using reference = const uint_fast32_t&;

  CutPointsIterator() : lattice_(nullptr), lattice_size_(0), position_(0) {}

  explicit CutPointsIterator(
      const LatticeT& lattice ABSL_ATTRIBUTE_LIFETIME_BOUND,
      const absl::flat_hash_set<const NodeT*>* ignore_nodes
          ABSL_ATTRIBUTE_LIFETIME_BOUND = nullptr)
      : lattice_(&lattice),
        ignore_nodes_(ignore_nodes),
        nodes_(lattice.begin_nodes().begin()),
        lattice_size_(lattice.size()),
        position_(0),
        internal_from_preceding_(0) {
    if (position_ < lattice_size_ && !VerifyCutPointAndAdvance()) {
      ++(*this);
    }
  }

  // End iterator.
  explicit CutPointsIterator(uint_fast32_t lattice_size)
      : nodes_(nullptr), position_(lattice_size + 1) {}

  [[maybe_unused]] pointer operator->() const { return position_; }
  reference operator*() const { return position_; }

  bool operator==(const CutPointsIterator& other) const {
    return position_ == other.position_;
  }
  [[maybe_unused]] bool operator!=(const CutPointsIterator& other) const {
    return !(*this == other);
  }

  CutPointsIterator<LatticeT>& operator++() {
    // An equivalent definition of a cut point is any position `i` that is not
    // internal to any node (`i: ∄ node: node.begin < i < node.end`).
    //
    // This algorithm goes from left to right and keeps track of the currently
    // known maximum count of internal positions to the right of the current
    // position. When the count drops to 0, we have found a cut point.
    //
    // For non-fully-connected lattices, we impose an additional constraint
    // that a cut point must not be at the start of a node that is not fully
    // connected to the left.
    while (true) {
      ++position_;
      if (ABSL_PREDICT_FALSE(position_ >= lattice_size_)) return *this;
      if (IsPotentialCutPoint()) {
        if (VerifyCutPointAndAdvance()) return *this;
      } else {
        AdvanceNonCutPoint();
      }
    }
    return *this;
  }

  [[maybe_unused]] CutPointsIterator<LatticeT> operator++(int) {
    auto copy = *this;
    ++(*this);
    return copy;
  }

  [[nodiscard]] bool AtEnd() const { return position_ == lattice_size_ + 1; }

  [[nodiscard]] const LatticeT& lattice() const { return *lattice_; }

  [[nodiscard]] const absl::flat_hash_set<const NodeT*>* absl_nullable
  ignore_nodes() const {
    return ignore_nodes_;
  }

 private:
  bool IsPotentialCutPoint() const {
    // If there are no more internal code points to the right of the previous
    // position and no internal code points from the current position,
    // then the current position is a potential cut point.
    return internal_from_preceding_ == 0 && internal_from_here_ == 0;
  }

  void AdvanceNonCutPoint() {
    if (internal_from_here_ > internal_from_preceding_) {
      // The previous position is followed by more internal code points than
      // we knew about. Update the currently known maximum.
      // -1 because we've advanced a code point.
      internal_from_preceding_ = internal_from_here_ - 1;
    } else {
      // We know about at least as many internal code points from this
      // position based on the nodes in the preceding positions.
      // Decrement the count because we've advanced a code point.
      --internal_from_preceding_;
    }
    uint_fast32_t max_end = position_ + 1;
    for (const auto* node : *(nodes_ + position_)) {
      if (ignore_nodes_ != nullptr && ignore_nodes_->contains(node)) continue;
      if (node->end() > max_end) max_end = node->end();
    }
    internal_from_here_ = max_end - (position_ + 1);
  }

  bool VerifyCutPointAndAdvance() {
    bool is_cutpoint = true;
    uint_fast32_t max_end = position_ + 1;
    for (const auto* node : *(nodes_ + position_)) {
      if (ignore_nodes_ != nullptr && ignore_nodes_->contains(node)) continue;
      if (node->end() > max_end) max_end = node->end();
      is_cutpoint = is_cutpoint && lattice_->is_fully_connected_left(node);
    }
    internal_from_here_ = max_end - (position_ + 1);
    return is_cutpoint;
  }

  const LatticeT* lattice_;
  const absl::flat_hash_set<const NodeT*>* ignore_nodes_;
  TextLatticeNodesArrayIterator<const NodeT> nodes_;
  uint_fast32_t lattice_size_;

  // The current cut point (code point index).
  uint_fast32_t position_;

  // The maximum number of internal code points to the right of the current
  // position (based on the length of nodes in previous positions).
  uint_fast32_t internal_from_preceding_;

  // The number of code points from the current position to the end of the
  // lattice that are internal to some node.
  uint_fast32_t internal_from_here_;
};

// See `CutPointsIterator`.
template <typename LatticeT>
  requires std::derived_from<LatticeT,
                             ReadOnlyTextLattice<typename LatticeT::value_type>>
gtl::iterator_range<CutPointsIterator<LatticeT>> CutPointsRange(
    const LatticeT& lattice ABSL_ATTRIBUTE_LIFETIME_BOUND,
    const absl::flat_hash_set<const typename LatticeT::value_type*>*
        ignore_nodes ABSL_ATTRIBUTE_LIFETIME_BOUND = nullptr) {
  return gtl::iterator_range<CutPointsIterator<LatticeT>>(
      CutPointsIterator<LatticeT>(lattice, ignore_nodes),
      CutPointsIterator<LatticeT>(lattice.size()));
}

// See `CutPointsIterator`.
template <typename LatticeT>
  requires std::derived_from<LatticeT,
                             ReadOnlyTextLattice<typename LatticeT::value_type>>
std::vector<uint32_t> FindCutPoints(const LatticeT& lattice) {
  std::vector<uint32_t> result;
  // For non-empty lattices, always begins with 0 and ends with lattice.size().
  result.reserve(2);
  for (const uint_fast32_t cut_point : CutPointsRange(lattice)) {
    result.push_back(cut_point);
  }
  return result;
}

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_TEXT_LATTICE_CUT_POINTS_H_
