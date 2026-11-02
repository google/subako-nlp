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

#ifndef SUBAKO_NLP_TEXT_LATTICE_TEXT_LATTICE_H_
#define SUBAKO_NLP_TEXT_LATTICE_TEXT_LATTICE_H_

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "gloop/util/gtl/iterator_range.h"
#include "subako_nlp/mallocator/mallocator.h"
#include "subako_nlp/text_lattice/nodes_array_iterator.h"
#include "subako_nlp/text_lattice/nodes_iterator.h"
#include "subako_nlp/text_lattice/text_lattice_node.h"
#include "subako_nlp/unicode/unicode_string.h"

namespace subako_nlp {

// Text lattice data storage.
// This is type-erased for downstream flexibility.
class TextLatticeData {
 public:
  const UnicodeString& text() const { return text_; }

  // Unicode code point length.
  std::size_t size() const { return text_.size(); }

  // UTF-8 length.
  std::size_t utf8_size() const { return text_.utf8_size(); }

  // Text as UTF-8.
  absl::string_view utf8_text() const { return text_.str(); }

  // The code point value at the given code point index.
  char32_t code_point(int index) const { return text_.code_point(index); }

  // The code point at `index` in UTF-8.
  // index is the code point index (not a UTF-8 byte index).
  absl::string_view utf8_code_point(int index) const {
    return text_.utf8_code_point(index);
  }

 protected:
  UnicodeString text_;
  std::vector<std::vector<TextLatticeNode*>> begin_nodes_;
  std::vector<std::vector<TextLatticeNode*>> end_nodes_;
};

// Text lattice methods that do not modify the text or insert/delete nodes.
//
// This is a typed interface to `TextLatticeData`
//
// These methods are in a separate class because they only depend on the node
// type, and not the allocator or the concrete lattice type.
//
// NOTE: This class must not contain any members that depend on `NodeT`.
// This is to allow `reinterpret_cast` of a `ReadOnlyTextLattice<ChildNode>&` to
// `ReadOnlyTextLattice<BaseNode>&`.
template <std::derived_from<TextLatticeNode> NodeT>
class ReadOnlyTextLattice : public TextLatticeData {
 public:
  using value_type = NodeT;

  // Returns bos node.
  NodeT* bos_node() const { return static_cast<NodeT*>(end_nodes_[0][0]); }

  // Returns eos node.
  NodeT* eos_node() const {
    return static_cast<NodeT*>(begin_nodes_[size()][0]);
  }

  gtl::iterator_range<TextLatticeNodesArrayIterator<const NodeT>> begin_nodes()
      const {
    return {TextLatticeNodesArrayIterator<const NodeT>{begin_nodes_.data()},
            TextLatticeNodesArrayIterator<const NodeT>{begin_nodes_.data() +
                                                       begin_nodes_.size()}};
  }

  gtl::iterator_range<TextLatticeNodesArrayIterator<NodeT>>
  mutable_begin_nodes() const {
    return {TextLatticeNodesArrayIterator<NodeT>{begin_nodes_.data()},
            TextLatticeNodesArrayIterator<NodeT>{begin_nodes_.data() +
                                                 begin_nodes_.size()}};
  }

  gtl::iterator_range<TextLatticeNodesArrayIterator<const NodeT>> end_nodes()
      const {
    return {TextLatticeNodesArrayIterator<const NodeT>{end_nodes_.data()},
            TextLatticeNodesArrayIterator<const NodeT>{end_nodes_.data() +
                                                       end_nodes_.size()}};
  }

  gtl::iterator_range<TextLatticeNodesArrayIterator<NodeT>> mutable_end_nodes()
      const {
    return {TextLatticeNodesArrayIterator<NodeT>{end_nodes_.data()},
            TextLatticeNodesArrayIterator<NodeT>{end_nodes_.data() +
                                                 end_nodes_.size()}};
  }

  // Returns nodes starting at `index`.
  absl::Span<NodeT* const> begin_nodes(std::size_t index) const {
    return absl::MakeSpan(
        reinterpret_cast<NodeT* const*>(begin_nodes_[index].data()),
        begin_nodes_[index].size());
  }

  // Returns nodes ending at `index`.
  absl::Span<NodeT* const> end_nodes(std::size_t index) const {
    return absl::MakeConstSpan(
        reinterpret_cast<NodeT* const*>(end_nodes_[index].data()),
        end_nodes_[index].size());
  }

  // Returns the nodes that have an edge into the given node.
  absl::Span<NodeT* const> prev_nodes(const NodeT* node) const {
    return end_nodes(node->begin());
  }

  // Whether there is an edge from `lnode` to `rnode`.
  // Requires: lnode->end() == rnode->begin()
  bool has_edge(const NodeT* lnode, const NodeT* rnode) const {
    DCHECK_EQ(lnode->end(), rnode->begin());
    return true;
  }

  // Whether there is at least one node that has an edge into the given node.
  bool has_prev_node(const NodeT* node) const {
    return !end_nodes(node->begin()).empty();
  }

  // Whether the given node has at least one outbound edge.
  bool has_next_node(const NodeT* node) const {
    return !begin_nodes(node->end()).empty();
  }

  // Whether the node has inbound edges from all adjacent nodes to the left.
  bool is_fully_connected_left(const NodeT* node) const { return true; }

  // A range of nodes in begin_nodes().
  //
  // This includes all the nodes with `node.begin()` in `[begin, end)`.
  TextLatticeNodesRange<NodeT> each_begin_node_in(size_t begin,
                                                  size_t end) const {
    return TextLatticeNodesRange(gtl::make_range(
        TextLatticeNodesArrayIterator<NodeT>{begin_nodes_.data() + begin},
        TextLatticeNodesArrayIterator<NodeT>{begin_nodes_.data() + end}));
  }

  // A range of nodes in begin_nodes().
  //
  // This includes all the nodes with `node.begin()` in `[begin, end)`, where
  // `begin` and `end` are byte indices.
  TextLatticeNodesRange<NodeT> each_begin_node_in_byte_range(
      size_t byte_begin, size_t byte_end) const {
    const size_t begin = text_.utf8_to_code_point_index(byte_begin);
    const size_t end = text_.utf8_to_code_point_index(byte_end);
    return each_begin_node_in(begin, end);
  }

  // A range of nodes in begin_nodes().
  TextLatticeNodesRange<NodeT> each_begin_node(bool include_eos = false) const {
    if (include_eos) return TextLatticeNodesRange(mutable_begin_nodes());
    return each_begin_node_in(0, begin_nodes_.size() - 1);
  }

  // A range of nodes in end_nodes().
  TextLatticeNodesRange<NodeT> each_end_node(bool include_bos = false) const {
    return TextLatticeNodesRange(mutable_end_nodes(),
                                 /*skip_first=*/!include_bos);
  }

  // A range of nodes in end_nodes() in reverse order.
  ReverseTextLatticeNodesRange<NodeT> reverse_each_end_node(
      bool include_bos = false) const {
    return ReverseTextLatticeNodesRange(mutable_end_nodes(),
                                        /*skip_last=*/!include_bos);
  }

  // Whether the node is allowed to appear in the decoded path (see
  // ViterbiDecoder).
  bool IsNodeAllowed(const NodeT* node) const { return true; }

  std::string DebugString() const {
    std::string result;
    for (std::size_t i = 0, len = this->size(); i < len; ++i) {
      for (const NodeT* node : this->begin_nodes(i)) {
        absl::StrAppend(&result, node->DebugString());
        result += '\n';
      }
    }
    return result;
  }
};

template <std::derived_from<TextLatticeNode> NodeT>
using TextLatticeDefaultAllocator =
    MAllocator<mallocator::AllocT<NodeT, 64>,
               mallocator::AllocT<char, 16384 * 16>>;

// See `TextLatticeNode` for the requirements on `NodeT`.
//
// `AllocatorT` must be a BaseAllocator that can allocate `NodeT` and `char`.
//
// The first template argument must be the class inheriting from `TextLattice`.
template <typename ConcreteLattice, std::derived_from<TextLatticeNode> NodeT,
          typename AllocatorT = TextLatticeDefaultAllocator<NodeT>,
          std::derived_from<ReadOnlyTextLattice<NodeT>> ReadOnlyLatticeT =
              ReadOnlyTextLattice<NodeT>>
class TextLattice : public ReadOnlyLatticeT {
 public:
  using value_type = NodeT;
  using allocator_type = AllocatorT;
  using read_only_type = ReadOnlyLatticeT;

  TextLattice() {
    static_assert(
        std::derived_from<
            ConcreteLattice,
            TextLattice<ConcreteLattice, NodeT, AllocatorT, ReadOnlyLatticeT>>,
        "ConcreteLattice must inherit from TextLattice (CRTP)");
  }

  // The lattice is moveable but not copyable.
  // It cannot be copyable, because it may own the sentence data that the
  // nodes have string views into.
  TextLattice(const TextLattice&) = delete;
  TextLattice& operator=(const TextLattice&) = delete;
  TextLattice(TextLattice&&) noexcept = default;
  TextLattice& operator=(TextLattice&&) noexcept = default;

  // Sets lattice's text.
  //
  // When `copy_text` is true, makes a copy of the text internally,
  // otherwise the `text` must outlive the lattice.
  //
  // This clears the lattice's data but preserves the decoding settings.
  absl::Status SetText(absl::string_view text, bool copy_text = false) {
    static_cast<ConcreteLattice*>(this)->ClearData();

    if (copy_text) {
      ABSL_ASSIGN_OR_RETURN(text, mutable_allocator()->AllocateString(text));
    }

    ABSL_RETURN_IF_ERROR(this->text_.Set(text));

    const std::size_t len = this->size();

    this->begin_nodes_.resize(len + 1);
    this->end_nodes_.resize(len + 1);

    for (int i = 0; i <= len; ++i) {
      this->begin_nodes_[i].reserve(nodes_to_reserve_per_position_);
      this->end_nodes_[i].reserve(nodes_to_reserve_per_position_);
    }

    auto* bos = NewNode();
    bos->set_surface(this->text_.str().substr(0, 0));
    bos->set_span(0, 0);
    this->end_nodes_[0].push_back(bos);

    auto* eos = NewNode();
    eos->set_surface(this->text_.str().substr(this->text_.str().size()));
    eos->set_span(len, len);
    this->begin_nodes_[len].push_back(eos);

    return absl::OkStatus();
  }

  // Node manipulation and inspection:

  // Returns a new node allocated by the lattice's allocator.
  NodeT* NewNode() { return mutable_allocator()->template New<NodeT>(); }

  // Inserts a new node at the span of [begin, end).
  // The surface is set to the [surface_begin, end) slice.
  //
  // This allows for excluding things like leading whitespace from the
  // node's surface prefix.
  //
  // `begin`, `surface_begin`, and `end` are Unicode code point indices (not
  // UTF-8 byte indices).
  //
  // Requires: 0 <= begin <= surface_begin < end < size()
  NodeT* Insert(int begin, int surface_begin, int end) {
    auto* node = NewNode();
    node->set_surface(this->text_.utf8_slice(surface_begin, end));
    node->set_span(begin, end);
    this->begin_nodes_[begin].push_back(node);
    this->end_nodes_[end].push_back(node);
    return node;
  }

  // Inserts a new node at the span of [begin, end).
  //
  // `begin` and `end` are Unicode code point indices (not UTF-8 byte indices).
  //
  // Requires: 0 <= begin < end < size()
  NodeT* Insert(int begin, int end) {
    return static_cast<ConcreteLattice*>(this)->Insert(begin, begin, end);
  }

  // Inserts a copy of the given node into the lattice and returns it.
  NodeT* CloneNode(const NodeT* node) {
    auto* result =
        static_cast<ConcreteLattice*>(this)->Insert(node->begin(), node->end());
    result->set_surface(node->surface());
    return result;
  }

  // Clear the lattice's data and settings.
  void Clear() {
    static_cast<ConcreteLattice*>(this)->ClearData();
    static_cast<ConcreteLattice*>(this)->ClearSettings();
  }

  // Clears sentence data and nodes.
  void ClearData() {
    this->begin_nodes_.clear();
    this->end_nodes_.clear();
    this->text_.clear();

    // Clears the allocator only if this lattice owns it.
    if (allocator_data_ != nullptr) allocator_data_->Clear();
  }

  // Clears settings.
  [[maybe_unused]] void ClearSettings() {}

  // Allocator:

  // Sets an allocator. The allocator will not be owned by the lattice.
  void SetAllocator(AllocatorT* allocator) {
    allocator_data_.reset();
    allocator_ = allocator;
  }

  // If `SetAllocator` has not been called, returns an Allocator owned by the
  // lattice, creating it if necessary. Otherwise, returns the previously set
  // allocator.
  AllocatorT* mutable_allocator() {
    if (allocator_ == nullptr) {
      allocator_data_ = std::make_unique<AllocatorT>();
      allocator_ = allocator_data_.get();
    }
    return allocator_;
  }

  // Deletes all the given nodes from the lattice.
  void DeleteNodes(std::vector<NodeT*> nodes) {
    if (nodes.empty()) return;
    auto nodes_span = absl::MakeSpan(nodes);

    absl::c_sort(nodes, [](const NodeT* a, const NodeT* b) {
      return a->begin() < b->begin() || (a->begin() == b->begin() && a < b);
    });
    {
      std::size_t span_begin = 0;
      std::uint32_t cur_begin = nodes[0]->begin();
      for (std::size_t i = 0; i < nodes.size(); ++i) {
        const auto* node = nodes[i];
        if (node->begin() != cur_begin) {
          static_cast<ConcreteLattice*>(this)->DeleteFromBegin(
              nodes_span.subspan(span_begin, i - span_begin));
          cur_begin = node->begin();
          span_begin = i;
        }
      }
      static_cast<ConcreteLattice*>(this)->DeleteFromBegin(
          nodes_span.subspan(span_begin));
    }

    absl::c_sort(nodes, [](const NodeT* a, const NodeT* b) {
      return a->end() < b->end() || (a->end() == b->end() && a < b);
    });
    {
      std::size_t span_begin = 0;
      std::uint32_t cur_end = nodes[0]->end();
      for (std::size_t i = 0; i < nodes.size(); ++i) {
        const auto* node = nodes[i];
        if (node->end() != cur_end) {
          static_cast<ConcreteLattice*>(this)->DeleteFromEnd(
              nodes_span.subspan(span_begin, i - span_begin));
          cur_end = node->end();
          span_begin = i;
        }
      }
      static_cast<ConcreteLattice*>(this)->DeleteFromEnd(
          nodes_span.subspan(span_begin));
    }
  }

 protected:
  // Deletes nodes from the `begin_nodes_` array.
  // `nodes` must all have the same `begin()` and be sorted by their address.
  // Child classes can override this method to customize `DeleteNodes` behavior.
  void DeleteFromBegin(absl::Span<NodeT*> nodes) {
    if (nodes.empty()) return;
    std::vector<TextLatticeNode*>& target =
        this->begin_nodes_[nodes[0]->begin()];
    target.erase(std::remove_if(target.begin(), target.end(),
                                [nodes](TextLatticeNode* node) {
                                  return absl::c_binary_search(
                                      nodes, reinterpret_cast<NodeT*>(node));
                                }),
                 target.end());
  }

  // Deletes nodes from the `end_nodes_` array.
  // `nodes` must all have the same `end()` and be sorted by their addres.
  // Child classes can override this method to customize `DeleteNodes` behavior.
  void DeleteFromEnd(absl::Span<NodeT*> nodes) {
    if (nodes.empty()) return;
    std::vector<TextLatticeNode*>& target = this->end_nodes_[nodes[0]->end()];
    target.erase(std::remove_if(target.begin(), target.end(),
                                [nodes](TextLatticeNode* node) {
                                  return absl::c_binary_search(
                                      nodes, reinterpret_cast<NodeT*>(node));
                                }),
                 target.end());
  }

  // Reserve memory for this many nodes for every position in the input text.
  std::size_t nodes_to_reserve_per_position_ = 8;

  AllocatorT* allocator_ = nullptr;
  std::unique_ptr<AllocatorT> allocator_data_;
};

// A `ReadOnlyTextLattice` that uses the `TextLatticeNodeWithPrevConstraints`
// node type, which allows for storing constraints on the incoming edges.
template <TextLatticeNodeWithPrevConstraintsConcept NodeT>
class ReadOnlyTextLatticeWithPrevConstraints
    : public ReadOnlyTextLattice<NodeT> {
  using Base = ReadOnlyTextLattice<NodeT>;

 public:
  using value_type = NodeT;

  // Returns the nodes that have an edge into the given node.
  absl::Span<NodeT* const> prev_nodes(const NodeT* node) const {
    if (is_fully_connected_left(node)) return Base::end_nodes(node->begin());
    return absl::MakeSpan(
        reinterpret_cast<NodeT* const*>(node->prev_constraints_->data()),
        node->prev_constraints_->size());
  }

  // Whether there is an edge from `lnode` to `rnode`.
  // Requires: lnode->end() == rnode->begin()
  bool has_edge(const NodeT* lnode, const NodeT* rnode) const {
    DCHECK_EQ(lnode->end(), rnode->begin());
    if (is_fully_connected_left(rnode)) return true;
    return absl::c_linear_search(*rnode->prev_constraints_, lnode);
  }

  // Whether there is at least one node that has an edge into the given node.
  bool has_prev_node(const NodeT* node) const {
    if (node->prev_constraints_ != nullptr &&
        !node->prev_constraints_->empty()) {
      return true;
    }
    return Base::has_prev_node(node);
  }

  // Whether there is at least one node that has an edge out of the given node.
  bool has_next_node(const NodeT* node) const {
    return absl::c_any_of(
        this->begin_nodes(node->end()),
        [this, node](const NodeT* rnode) { return has_edge(node, rnode); });
  }

  // Whether the node has inbound edges from all adjacent nodes to the left.
  bool is_fully_connected_left(const NodeT* node) const {
    return node->prev_constraints_ == nullptr ||
           node->prev_constraints_->empty() ||
           node->prev_constraints_->size() ==
               Base::end_nodes(node->begin()).size();
  }

  std::string DebugString() const {
    std::string result;
    for (std::size_t i = 0, len = this->size(); i < len; ++i) {
      for (const NodeT* node : this->begin_nodes(i)) {
        absl::StrAppend(&result, node->DebugString());
        if (!is_fully_connected_left(node)) {
          absl::StrAppend(
              &result, " <- ",
              absl::StrJoin(prev_nodes(node), " | ",
                            [](std::string* out, const NodeT* node) {
                              out->append(node->DebugString());
                            }));
        }
        result += '\n';
      }
    }
    return result;
  }
};

template <std::derived_from<TextLatticeNode> NodeT>
using TextLatticeWithPrevConstraintsDefaultAllocator =
    MAllocator<TextLatticeDefaultAllocator<NodeT>,
               mallocator::AllocT<TextLatticeNodePrevConstraintsVector, 8>>;

// A `TextLattice` that uses the `TextLatticeNodeWithPrevConstraints` node type,
// which allows for storing constraints on the incoming edges.
template <typename SelfT, TextLatticeNodeWithPrevConstraintsConcept NodeT,
          typename AllocatorT =
              TextLatticeWithPrevConstraintsDefaultAllocator<NodeT>,
          std::derived_from<ReadOnlyTextLatticeWithPrevConstraints<NodeT>>
              ReadOnlyLatticeT = ReadOnlyTextLatticeWithPrevConstraints<NodeT>>
class TextLatticeWithPrevConstraints
    : public TextLattice<SelfT, NodeT, AllocatorT, ReadOnlyLatticeT> {
 public:
  using allocator_type = AllocatorT;
  using value_type = NodeT;

  // By default, the lattice is fully connected.
  // For each `rnode` that this method is called for, the edges into `rnode` are
  // limited to the `lnode`s passed here.
  // Requires: lnode->end() == rnode->begin()
  void add_constraint(NodeT* lnode, NodeT* rnode) {
    DCHECK_EQ(lnode->end(), rnode->begin());
    // Linear scan to check for duplicates is OK because we don't expect more
    // than a few constraints (< 10).
    if (rnode->prev_constraints_ == nullptr) {
      rnode->prev_constraints_ = NewPrevConstraints();
    }
    if (absl::c_find(*rnode->prev_constraints_, lnode) ==
        rnode->prev_constraints_->end()) {
      rnode->prev_constraints_->push_back(lnode);
    }
  }

  // Removes all edges between all lnodes and all rnodes.
  //
  // If after the removal an rnode has no incoming edges, then it gets deleted
  // from the lattice.
  //
  // Pre-requisite: `lnode.end() == rnode.begin()` for all nodes.
  void RemoveEdges(absl::flat_hash_set<NodeT*> lnodes,
                   absl::Span<NodeT*> rnodes) {
    if (lnodes.empty() || rnodes.empty()) return;
    const absl::Span<NodeT* const> all_lnodes =
        this->end_nodes(rnodes.front()->begin());
    std::vector<NodeT*> to_delete;
    for (NodeT* rnode : rnodes) {
      if (rnode->prev_constraints_ == nullptr ||
          rnode->prev_constraints_->empty()) {
        if (all_lnodes.size() == lnodes.size()) {
          to_delete.push_back(rnode);
          continue;
        }
        for (NodeT* lnode : all_lnodes) {
          if (!lnodes.contains(lnode)) {
            if (rnode->prev_constraints_ == nullptr) {
              rnode->prev_constraints_ = NewPrevConstraints();
            }
            rnode->prev_constraints_->push_back(lnode);
          }
        }
      } else {
        rnode->prev_constraints_->erase(
            std::remove_if(rnode->prev_constraints_->begin(),
                           rnode->prev_constraints_->end(),
                           [&lnodes](TextLatticeNode* node) {
                             return lnodes.contains(
                                 reinterpret_cast<NodeT*>(node));
                           }),
            rnode->prev_constraints_->end());
        if (rnode->prev_constraints_->empty()) to_delete.push_back(rnode);
      }
    }
    this->DeleteNodes(std::move(to_delete));
  }

  // Removes constraints if fully connected.
  void OptimizePrevConstraints(NodeT* node) {
    if (node->prev_constraints_ == nullptr) return;
    if (node->prev_constraints_->size() ==
        this->end_nodes_[node->begin()].size()) {
      node->prev_constraints_->clear();
      node->prev_constraints_->shrink_to_fit();
    }
  }

 private:
  TextLatticeNodePrevConstraintsVector* NewPrevConstraints() {
    return this->mutable_allocator()
        ->template New<TextLatticeNodePrevConstraintsVector>();
  }
};

template <typename Derived, typename Base, typename NodeT>
concept OverridesCustomHasEdge =
    !std::is_same_v<decltype(&Derived::has_edge),
                    bool (Base::*)(const NodeT*, const NodeT*) const>;

// A ReadOnlyTextLattice that uses the has_edge() method of the concrete
// lattice to determine which nodes have an edge into the given node.
//
// Requires the child class to implement:
//
//     // Returns whether there is an edge from `lnode` to `rnode`.
//     // Requires: lnode->end() == rnode->begin()
//     bool has_edge(const NodeT* lnode, const NodeT* rnode) const
template <typename ConcreteReadOnlyLatticeT,
          std::derived_from<TextLatticeNode> NodeT>
class ReadOnlyTextLatticeWithCustomEdgeConstraint
    : public ReadOnlyTextLattice<NodeT> {
  using Base = ReadOnlyTextLattice<NodeT>;

 public:
  using value_type = NodeT;

  ReadOnlyTextLatticeWithCustomEdgeConstraint() {
    static_assert(std::derived_from<ConcreteReadOnlyLatticeT,
                                    ReadOnlyTextLatticeWithCustomEdgeConstraint<
                                        ConcreteReadOnlyLatticeT, NodeT>>,
                  "ConcreteReadOnlyLatticeT must inherit from "
                  "ReadOnlyTextLatticeWithCustomEdgeConstraint (CRTP)");
    static_assert(
        OverridesCustomHasEdge<ConcreteReadOnlyLatticeT,
                               ReadOnlyTextLatticeWithCustomEdgeConstraint,
                               NodeT>,
        "ConcreteReadOnlyLatticeT must override `bool has_edge(const "
        "NodeT*, const NodeT*) const`");
  }

  // An iterator that yields the nodes that have an edge into the given node,
  // as specified by the concrete lattice's has_edge() method.
  class PrevNodesIterator {
   public:
    using iterator_category = std::input_iterator_tag;
    using value_type = NodeT*;
    using difference_type = std::ptrdiff_t;
    using reference = NodeT*;
    using pointer = NodeT*;

    PrevNodesIterator()
        : lattice_(nullptr), node_(nullptr), prev_node_(nullptr) {}

    explicit PrevNodesIterator(const ConcreteReadOnlyLatticeT* lattice,
                               const NodeT* node)
        : lattice_(lattice), node_(node) {
      Advance();
    }

    bool operator==(const PrevNodesIterator& other) const {
      return node_ == other.node_ && prev_node_ == other.prev_node_;
    }

    reference operator*() const { return const_cast<NodeT*>(prev_node_); }
    pointer operator->() const { return const_cast<NodeT*>(prev_node_); }

    PrevNodesIterator& operator++() {
      Advance();
      return *this;
    }

    PrevNodesIterator operator++(int) {
      PrevNodesIterator tmp = *this;
      Advance();
      return tmp;
    }

   private:
    void Advance() {
      DCHECK(node_ != nullptr) << "Advancing past the end iterator.";
      prev_node_ = nullptr;
      absl::Span<NodeT* const> end_nodes = lattice_->end_nodes(node_->begin());
      const size_t len = end_nodes.size();
      while (++index_ < len) {
        if (lattice_->has_edge(end_nodes[index_], node_)) {
          prev_node_ = end_nodes[index_];
          break;
        }
      }
      // Reached the end of the list.
      if (prev_node_ == nullptr) node_ = nullptr;
    }

    const ConcreteReadOnlyLatticeT* lattice_;
    const NodeT* node_;
    const NodeT* prev_node_;
    std::size_t index_ = std::size_t(-1);
  };
  static_assert(std::input_iterator<PrevNodesIterator>);

  // Returns an iterator range that yields the nodes that have an edge into the
  // given node.
  gtl::iterator_range<PrevNodesIterator> prev_nodes(const NodeT* node) const {
    return gtl::iterator_range<PrevNodesIterator>(
        PrevNodesIterator(static_cast<const ConcreteReadOnlyLatticeT*>(this),
                          node),
        PrevNodesIterator());
  }

  // Calls the concrete lattice's has_edge() method.
  bool has_edge(const NodeT* lnode, const NodeT* rnode) const {
    return static_cast<const ConcreteReadOnlyLatticeT*>(this)->has_edge(lnode,
                                                                        rnode);
  }

  // Whether there is at least one node that has an edge into the given node.
  bool has_prev_node(const NodeT* node) const {
    return !prev_nodes(node).empty();
  }

  // Whether there is at least one node that has an edge out of the given node.
  bool has_next_node(const NodeT* node) const {
    return absl::c_any_of(
        this->begin_nodes(node->end()),
        [this, node](const NodeT* rnode) { return has_edge(node, rnode); });
  }

  // Whether the node has inbound edges from all adjacent nodes to the left.
  bool is_fully_connected_left(const NodeT* node) const {
    for (const NodeT* left_node : Base::end_nodes(node->begin())) {
      if (!has_edge(left_node, node)) return false;
    }
    return true;
  }

  std::string DebugString() const {
    std::string result;
    for (std::size_t i = 0, len = this->size(); i < len; ++i) {
      for (const NodeT* node : this->begin_nodes(i)) {
        absl::StrAppend(&result, node->DebugString());
        if (!is_fully_connected_left(node)) {
          absl::StrAppend(
              &result, " <- ",
              absl::StrJoin(prev_nodes(node), " | ",
                            [](std::string* out, const NodeT* node) {
                              out->append(node->DebugString());
                            }));
        }
        result += '\n';
      }
    }
    return result;
  }
};

// A `TextLattice` that uses the `TextLatticeNodeWithCustomEdgeConstraint` node
// type, which allows for storing constraints on the incoming edges.
//
// Requires the child class or the `ReadOnlyLatticeT` to implement `has_edge`:
//
//     // Returns whether there is an edge from `lnode` to `rnode`.
//     // Requires: lnode->end() == rnode->begin()
//     bool has_edge(const NodeT* lnode, const NodeT* rnode) const
template <typename SelfT, std::derived_from<TextLatticeNode> NodeT,
          typename AllocatorT = TextLatticeDefaultAllocator<NodeT>,
          typename ConstraintProvider = SelfT,
          std::derived_from<ReadOnlyTextLatticeWithCustomEdgeConstraint<
              ConstraintProvider, NodeT>>
              ReadOnlyLatticeT = ReadOnlyTextLatticeWithCustomEdgeConstraint<
                  ConstraintProvider, NodeT>>
class TextLatticeWithCustomEdgeConstraint
    : public TextLattice<SelfT, NodeT, AllocatorT, ReadOnlyLatticeT> {
 public:
  using allocator_type = AllocatorT;
  using value_type = NodeT;
};

// Computes the set of nodes which aren't part of any full path from BOS to EOS.
template <typename LatticeT>
  requires std::derived_from<LatticeT,
                             ReadOnlyTextLattice<typename LatticeT::value_type>>
absl::flat_hash_set<const typename LatticeT::value_type*> UnreachableNodes(
    const LatticeT& lattice) {
  using NodeT = typename LatticeT::value_type;
  absl::flat_hash_set<const NodeT*> unreachable_nodes;
  const auto is_reachable = [&unreachable_nodes](const NodeT* node) {
    return !unreachable_nodes.contains(node);
  };

  // Iterate forward through the lattice and identify nodes that aren't
  // connected to BOS.
  for (const NodeT& rnode : lattice.each_end_node()) {
    if (!absl::c_any_of(lattice.prev_nodes(&rnode), is_reachable)) {
      unreachable_nodes.insert(&rnode);
    }
  }

  if (!absl::c_any_of(lattice.prev_nodes(lattice.eos_node()), is_reachable)) {
    unreachable_nodes.insert(lattice.eos_node());
  }

  // Do the same thing going backwards to find nodes not connected to EOS.
  for (const NodeT& lnode :
       lattice.reverse_each_end_node(/*include_bos=*/true)) {
    bool has_forward_edge_to_reachable = false;
    for (const NodeT* rnode : lattice.begin_nodes(lnode.end())) {
      if (is_reachable(rnode) && lattice.has_edge(&lnode, rnode)) {
        has_forward_edge_to_reachable = true;
        break;
      }
    }
    if (!has_forward_edge_to_reachable) unreachable_nodes.insert(&lnode);
  }

  return unreachable_nodes;
}

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_TEXT_LATTICE_TEXT_LATTICE_H_
