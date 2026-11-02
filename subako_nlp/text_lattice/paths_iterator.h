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

#ifndef SUBAKO_NLP_TEXT_LATTICE_PATHS_ITERATOR_H_
#define SUBAKO_NLP_TEXT_LATTICE_PATHS_ITERATOR_H_

#include <algorithm>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <iterator>
#include <memory>
#include <ostream>
#include <type_traits>
#include <vector>

#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/memory/memory.h"
#include "absl/types/span.h"
#include "gloop/util/gtl/unique_array.h"

namespace subako_nlp {

// Represents a node in the lattice via its `begin` code point index and
// its index in the respective `begin_nodes` array.
struct TextLatticePathNodePosition {
  std::uint32_t begin;  // node.begin
  std::uint32_t index;  // index in the begin_nodes array

  bool operator==(const TextLatticePathNodePosition& rhs) const {
    return begin == rhs.begin && index == rhs.index;
  }
  [[maybe_unused]] bool operator!=(
      const TextLatticePathNodePosition& rhs) const {
    return !(*this == rhs);
  }
};

enum class TextLatticePathOrdering {
  kDefaultOrdering,

  // Paths are ordered from the shortest (the one that contains the least number
  // of nodes), to the longest one.
  kFromShortestToLongest
};

template <typename LatticeT>
typename LatticeT::value_type* GetNode(const LatticeT& lattice,
                                       TextLatticePathNodePosition pos) {
  return lattice.begin_nodes(pos.begin)[pos.index];
}

// A single path in the lattice.
template <typename LatticeT>
struct TextLatticePath {
  class iterator {
    using NodeT = typename LatticeT::value_type;

   public:
    using iterator_category = std::random_access_iterator_tag;
    using value_type = NodeT;
    using reference = std::add_lvalue_reference_t<value_type>;
    using pointer = std::add_pointer_t<value_type>;
    using difference_type = std::ptrdiff_t;

    iterator() : lattice_(nullptr), positions_(nullptr), index_(0) {}
    iterator(const LatticeT& lattice_,
             const std::vector<TextLatticePathNodePosition>& positions,
             const std::size_t index)
        : lattice_(&lattice_), positions_(positions.data()), index_(index) {}

    reference operator*() const { return *operator->(); }
    pointer operator->() const {
      return GetNode(*lattice_, positions_[index_]);
    }

    bool operator==(const iterator& rhs) const { return index_ == rhs.index_; }
    bool operator!=(const iterator& rhs) const { return !(*this == rhs); }
    std::strong_ordering operator<=>(const iterator& rhs) const {
      return index_ <=> rhs.index_;
    }

    iterator& operator++() {
      ++index_;
      return *this;
    }
    iterator operator++(int) {
      auto copy = *this;
      ++(*this);
      return copy;
    }
    iterator& operator--() {
      --index_;
      return *this;
    }
    iterator operator--(int) {
      auto copy = *this;
      --(*this);
      return copy;
    }
    iterator& operator+=(difference_type d) {
      index_ += d;
      return *this;
    }
    friend iterator operator+(iterator it, const difference_type d) {
      it += d;
      return it;
    }
    friend iterator operator+(const difference_type d, iterator it) {
      it += d;
      return it;
    }
    iterator& operator-=(difference_type d) {
      index_ -= d;
      return *this;
    }
    iterator operator-(difference_type d) const {
      iterator it = *this;
      it -= d;
      return it;
    }

    reference operator[](difference_type d) const { return *(*this + d); }

    [[maybe_unused]] difference_type operator-(const iterator& x) const {
      return index_ - x.index_;
    }

   private:
    const LatticeT* lattice_;
    const TextLatticePathNodePosition* positions_;
    std::size_t index_;
  };

  using value_type = typename std::iterator_traits<iterator>::value_type;

  iterator begin() const { return iterator(*lattice, positions, 0); }
  iterator end() const {
    return iterator(*lattice, positions, positions.size());
  }

  bool operator==(const TextLatticePath<LatticeT>& rhs) const {
    return positions == rhs.positions;
  }
  bool operator!=(const TextLatticePath<LatticeT>& rhs) const {
    return !(*this == rhs);
  }

  const LatticeT* lattice = nullptr;
  std::vector<TextLatticePathNodePosition> positions;
};

template <typename LatticeT>
std::ostream& operator<<(std::ostream& os,
                         const TextLatticePath<LatticeT>& path) {
  auto it = path.begin();
  const auto end = path.end();
  if (it != end) {
    os << it->DebugString();
    while (++it != end) os << " → " << it->DebugString();
  }
  return os;
}

// Iterates over paths in the given lattice that begin and end at the
// given text positions.
template <typename LatticeT>
class TextLatticePathsIterator {
  using NodeT = typename LatticeT::value_type;
  using iterator = TextLatticePathsIterator<LatticeT>;

 public:
  using iterator_category = std::forward_iterator_tag;
  using value_type = const TextLatticePath<LatticeT>;
  using reference = std::add_lvalue_reference_t<value_type>;
  using pointer = std::add_pointer_t<value_type>;
  using difference_type = std::ptrdiff_t;

  TextLatticePathsIterator() = default;

  TextLatticePathsIterator(const LatticeT& lattice, std::size_t begin,
                           std::size_t end, bool at_end,
                           TextLatticePathOrdering path_ordering =
                               TextLatticePathOrdering::kDefaultOrdering)
      : begin_(begin), end_(end) {
    path_.lattice = &lattice;
    if (!at_end) FindInitialPath(path_ordering);
  }

  TextLatticePathsIterator(const TextLatticePathsIterator& other)
      : path_(other.path_),
        begin_(other.begin_),
        end_(other.end_),
        search_root_(other.search_root_),
        search_stack_(other.search_stack_),
        max_path_length_(other.max_path_length_),
        path_length_(other.path_length_) {
    CopyUniquePtrsFromOther(other);
  }

  TextLatticePathsIterator& operator=(const TextLatticePathsIterator& other) {
    path_ = other.path_;
    begin_ = other.begin_;
    end_ = other.end_;
    search_root_ = other.search_root_;
    search_stack_ = other.search_stack_;
    max_path_length_ = other.max_path_length_;
    path_length_ = other.path_length_;
    CopyUniquePtrsFromOther(other);
    return *this;
  }

  TextLatticePathsIterator(TextLatticePathsIterator&&) noexcept = default;
  TextLatticePathsIterator& operator=(TextLatticePathsIterator&&) noexcept =
      default;

  uint32_t lattice_begin() const { return begin_; }
  uint32_t lattice_end() const { return end_; }

  reference operator*() const { return path_; }
  pointer operator->() const { return &path_; }

  bool operator==(const iterator& rhs) const { return path_ == rhs.path_; }
  bool operator!=(const iterator& rhs) const { return !(*this == rhs); }
  iterator& operator++() {
    NextPath();
    return *this;
  }

  iterator operator++(int) {
    auto copy = *this;
    ++(*this);
    return copy;
  }

 private:
  void CopyUniquePtrsFromOther(const TextLatticePathsIterator& other) {
    if (other.visited_ != nullptr) {
      visited_ = gtl::MakeUniqueArrayForOverwrite<std::uint32_t>(end_ - begin_);
      std::copy(other.visited_.data(), other.visited_.data() + (end_ - begin_),
                visited_.data());
    }
    if (other.viable_path_lengths_ != nullptr) {
      viable_path_lengths_ = std::make_unique<
          absl::flat_hash_map<const NodeT*, absl::btree_set<std::uint32_t>>>(
          other.viable_path_lengths_->begin(),
          other.viable_path_lengths_->end());
    }
  }

  void FindInitialPath(TextLatticePathOrdering path_ordering) {
    if (begin_nodes(begin_).empty()) return;
    if (path_ordering == TextLatticePathOrdering::kFromShortestToLongest) {
      InitPathLength();
    }
    InitVisited();
    NextPath();
  }

  void InitPathLength() {
    viable_path_lengths_ = std::make_unique<
        absl::flat_hash_map<const NodeT*, absl::btree_set<std::uint32_t>>>();
    auto& viable_path_lengths = *viable_path_lengths_;
    for (int end_index = end_; end_index > begin_; --end_index) {
      for (const NodeT* node : end_nodes(end_index)) {
        if (node->end() == end_) {
          // Initialize number of paths for the nodes which end at the span's
          // end.
          viable_path_lengths[node].insert(1);
        }
        for (const NodeT* rnode : begin_nodes(end_index)) {
          if (rnode->end() > end_ || !path_.lattice->has_edge(node, rnode)) {
            continue;
          }
          for (const std::uint32_t rnode_length : viable_path_lengths[rnode]) {
            const std::uint32_t path_length = rnode_length + 1;
            viable_path_lengths[node].insert(path_length);
            max_path_length_ = std::max(max_path_length_, path_length);
          }
        }
      }
    }
  }

  void NextPath() {
    for (; path_length_ <= max_path_length_; ++path_length_) {
      for (; search_root_ < begin_nodes(begin_).size(); ++search_root_) {
        const NodeT* node = GetNode({begin_, search_root_});
        if (node->end() > end_) {  // out-of-range
          continue;
        }
        if (viable_path_lengths_ != nullptr &&
            !(*viable_path_lengths_)[node].contains(path_length_)) {
          continue;
        }
        search_stack_.push_back({begin_, search_root_});
        while (!search_stack_.empty()) {
          const auto pos = search_stack_.back();
          search_stack_.pop_back();

          if (IsVisited(pos)) continue;
          const auto* node = GetNode(pos);

          // Maintain the current path.
          bool backtracked = false;
          while (!path_.positions.empty() &&
                 path_.positions.back().begin >= pos.begin) {
            path_.positions.pop_back();
            backtracked = true;
          }
          path_.positions.push_back(pos);

          // Can re-visit all the nodes to the right after backtracking.
          if (backtracked) ClearVisited(pos.begin);
          MarkVisited(pos);

          // Successfully reached the end.
          if (node->end() == end_) return;

          const auto end_index = node->end();
          for (std::uint32_t i = begin_nodes(end_index).size(); i-- > 0;) {
            const auto rnode = GetNode({end_index, i});
            if (rnode->end() > end_ || !path_.lattice->has_edge(node, rnode)) {
              continue;
            }

            // When paths length is considered, expand only to those nodes which
            // have paths with the required length starting from them.
            if (viable_path_lengths_ != nullptr &&
                !(*viable_path_lengths_)[rnode].contains(
                    path_length_ - path_.positions.size())) {
              continue;
            }
            search_stack_.push_back({end_index, i});
          }
        }
      }
      search_root_ = 0;
      path_.positions.clear();
      search_stack_.clear();
      ClearVisited(begin_);
    }
  }

  void InitVisited() {
    visited_ = gtl::MakeUniqueArray<std::uint32_t>(end_ - begin_);
  }

  void MarkVisited(TextLatticePathNodePosition pos) {
    visited_[pos.begin - begin_] = pos.index + 1;
  }

  bool IsVisited(TextLatticePathNodePosition pos) const {
    return visited_[pos.begin - begin_] > pos.index;
  }

  void ClearVisited(std::uint32_t from) {
    std::fill_n(visited_.data() + (from - begin_), end_ - from, 0);
  }

  NodeT* GetNode(TextLatticePathNodePosition pos) {
    return path_.lattice->begin_nodes(pos.begin)[pos.index];
  }

  absl::Span<NodeT* const> begin_nodes(std::size_t index) const {
    return path_.lattice->begin_nodes(index);
  }

  absl::Span<NodeT* const> end_nodes(std::size_t index) const {
    return path_.lattice->end_nodes(index);
  }

  TextLatticePath<LatticeT> path_;
  std::uint32_t begin_;
  std::uint32_t end_;

  std::uint32_t search_root_ = 0;
  std::vector<TextLatticePathNodePosition> search_stack_;

  // Keeps track of which nodes we've visited.
  //
  // We take advantage of knowing the visitation order, so we only need to store
  // the exclusive visited index end for each begin position.
  gtl::UniqueArray<std::uint32_t> visited_;

  // Stores a mapping from node pointers to all possible length of paths (in the
  // number of nodes in the path) that start at the node and end at the `end_`.
  std::unique_ptr<
      absl::flat_hash_map<const NodeT*, absl::btree_set<std::uint32_t>>>
      viable_path_lengths_;

  // Maximal path length (in the number of nodes in the path) for nodes in the
  // span [`begin_`, `end_`).
  std::uint32_t max_path_length_ = 1;

  // Current path length. Used only when enumerated paths are ordered by length.
  std::uint32_t path_length_ = 1;
};

// TextLatticePathsIterator pair.
template <typename LatticeT>
class TextLatticePathsRange {
 public:
  using iterator = TextLatticePathsIterator<LatticeT>;
  using value_type = typename std::iterator_traits<iterator>::value_type;

  TextLatticePathsRange(const LatticeT& lattice, std::uint32_t begin,
                        std::uint32_t end,
                        TextLatticePathOrdering path_ordering =
                            TextLatticePathOrdering::kDefaultOrdering)
      : begin_(iterator(lattice, begin, end, /*at_end=*/false, path_ordering)),
        end_(iterator(lattice, begin, end, /*at_end=*/true, path_ordering)) {}

  explicit TextLatticePathsRange(const LatticeT& lattice,
                                 TextLatticePathOrdering path_ordering =
                                     TextLatticePathOrdering::kDefaultOrdering)
      : TextLatticePathsRange(lattice, 0, lattice.size(), path_ordering) {}

  iterator begin() const { return begin_; }
  iterator end() const { return end_; }
  bool empty() const { return begin_ == end_; }
  std::size_t size() const { return std::distance(begin_, end_); }

 private:
  iterator begin_, end_;
};

// Template deduction guides for constructors:
template <typename LatticeT>
TextLatticePathsRange(const LatticeT& lattice, std::uint32_t begin,
                      std::uint32_t end,
                      TextLatticePathOrdering path_ordering =
                          TextLatticePathOrdering::kDefaultOrdering)
    -> TextLatticePathsRange<LatticeT>;

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_TEXT_LATTICE_PATHS_ITERATOR_H_
