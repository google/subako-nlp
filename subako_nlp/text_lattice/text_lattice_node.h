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

#ifndef SUBAKO_NLP_TEXT_LATTICE_TEXT_LATTICE_NODE_H_
#define SUBAKO_NLP_TEXT_LATTICE_TEXT_LATTICE_NODE_H_

#include <concepts>
#include <cstdint>
#include <string>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/container/inlined_vector.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "subako_nlp/unicode/unicode_string.h"

namespace subako_nlp {

class TextLatticeNode;

template <std::derived_from<TextLatticeNode> NodeT>
class ReadOnlyTextLattice;

// Basic node data for a node in a TextLattice.
// Contains positional information (the span of the node).
class TextLatticeNode {
 public:
  TextLatticeNode() = default;

  std::uint32_t begin() const { return begin_; }
  std::uint32_t end() const { return end_; }
  std::uint32_t surface_size() const { return surface_size_; }
  absl::string_view surface() const {
    return absl::string_view(surface_ptr_, surface_size_);
  }

  // Returns the whitespace prefix of the node.
  // This is only different from `begin()` in lattices where whitespace is
  // represented implicitly (e.g. Mecari),
  absl::string_view leading_whitespace(
      const UnicodeString& lattice_text) const {
    return lattice_text.utf8_slice(begin_, surface_begin(lattice_text));
  }

  // Returns the begin code point index of the node's surface.
  // This is only different from `begin()` in lattices where whitespace is
  // represented implicitly (e.g. Mecari),
  uint32_t surface_begin(const UnicodeString& lattice_text) const {
    return lattice_text.utf8_to_code_point_index(surface_ptr_ -
                                                 lattice_text.str().data());
  }

  // Test-only.
  explicit TextLatticeNode(absl::string_view surface, std::uint32_t begin = 0,
                           std::uint32_t end = 0)
      : surface_ptr_(surface.data()),
        surface_size_(surface.size()),
        begin_(begin),
        end_(end) {}

  void Clear() {
    // Does not clear `surface_ptr/size_`, `begin_`, and `end_`
    // because the lattice is guaranteed to initialize them.
  }

  std::string DebugString() const {
    return absl::StrCat(begin(), ", ", end(), ", ", surface());
  }

 private:
  void set_surface(absl::string_view surface) {
    surface_ptr_ = surface.data();
    surface_size_ = surface.size();
  }

  void set_span(std::uint32_t begin, std::uint32_t end) {
    begin_ = begin;
    end_ = end;
  }

  // Node surface (text).
  // Points into the lattice text and is populated by the lattice.
  const char* surface_ptr_;

  // Size of the surface (# of bytes).
  std::uint32_t surface_size_;

  // Unicode code point begin index of the node span.
  std::uint32_t begin_;

  // Unicode code point end index of the node span (exclusive).
  std::uint32_t end_;

  template <typename, std::derived_from<TextLatticeNode> T, typename,
            std::derived_from<ReadOnlyTextLattice<T>> ReadOnlyLatticeT>
  friend class TextLattice;

  template <std::derived_from<TextLatticeNode>>
  friend class ReadOnlyTextLattice;
};

template <typename Base>
class TextLatticeNodeWithPrevConstraints;

template <typename T>
concept TextLatticeNodeWithPrevConstraintsConcept = requires(T* t) {
  []<typename B>(TextLatticeNodeWithPrevConstraints<B>*) {}(t);
};

template <TextLatticeNodeWithPrevConstraintsConcept>
class ReadOnlyTextLatticeWithPrevConstraints;

using TextLatticeNodePrevConstraintsVector =
    absl::InlinedVector<TextLatticeNode*, 8>;

// TextLatticeNodeWithPrevConstraints extends `Base` (default `TextLatticeNode`)
// with the ability to store explicit constraints on the node's inbound edges.
//
// This is implemented as a mixin template rather than multiple inheritance.
// Multiple inheritance prevents the compiler from using the tail padding of
// sibling bases under standard C++ ABI layout rules. By linearizing the
// inheritance tree (using templates like
// `TextLatticeNodeWithPrevConstraints<BaseNode>`), downstream properties can be
// stacked in a single-inheritance pipeline, eliminating inheritance padding
// gaps and significantly reducing node memory footprint.
//
// If inheriting from this class, the derived class must call
// `TextLatticeNodeWithPrevConstraints::Clear()` in its own `Clear()`
// method.
template <typename Base = TextLatticeNode>
class TextLatticeNodeWithPrevConstraints : public Base {
 public:
  using Base::Base;

  ABSL_ATTRIBUTE_REINITIALIZES
  void Clear() {
    Base::Clear();
    prev_constraints_ = nullptr;
  }

  template <TextLatticeNodeWithPrevConstraintsConcept>
  friend class ReadOnlyTextLatticeWithPrevConstraints;

  template <typename, TextLatticeNodeWithPrevConstraintsConcept T, typename,
            std::derived_from<ReadOnlyTextLatticeWithPrevConstraints<T>>
                ReadOnlyLatticeT>
  friend class TextLatticeWithPrevConstraints;

 private:
  // By default, adjacent nodes are fully connected.
  // Setting `prev_constraints` limits the node's inbound edges to these.
  TextLatticeNodePrevConstraintsVector* prev_constraints_ = nullptr;
};

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_TEXT_LATTICE_TEXT_LATTICE_NODE_H_
