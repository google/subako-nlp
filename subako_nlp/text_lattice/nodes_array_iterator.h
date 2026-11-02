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

#ifndef SUBAKO_NLP_TEXT_LATTICE_NODES_ARRAY_ITERATOR_H_
#define SUBAKO_NLP_TEXT_LATTICE_NODES_ARRAY_ITERATOR_H_

#include <compare>
#include <cstddef>
#include <iterator>
#include <type_traits>
#include <vector>

#include "absl/types/span.h"
#include "subako_nlp/text_lattice/text_lattice_node.h"

namespace subako_nlp {

// A typed random-access iterator wrapper over a type-erased span of node
// pointer vectors.
template <typename NodeT>
class TextLatticeNodesArrayIterator {
  using iterator = TextLatticeNodesArrayIterator<NodeT>;

 public:
  using iterator_category = std::random_access_iterator_tag;
  using value_type = absl::Span<NodeT* const>;
  using reference = value_type;
  using pointer = void;
  using difference_type = std::ptrdiff_t;

  TextLatticeNodesArrayIterator() : it_(nullptr) {}

  explicit TextLatticeNodesArrayIterator(
      const std::vector<TextLatticeNode*>* it)
      : it_(it) {}

  absl::Span<NodeT* const> operator*() const {
    const std::vector<TextLatticeNode*>& vec = *it_;
    return absl::MakeSpan(reinterpret_cast<NodeT* const*>(vec.data()),
                          vec.size());
  }

  bool operator==(const iterator& rhs) const { return it_ == rhs.it_; }
  bool operator!=(const iterator& rhs) const { return !(*this == rhs); }
  std::strong_ordering operator<=>(const iterator& rhs) const {
    return it_ <=> rhs.it_;
  }

  iterator& operator++() {
    ++it_;
    return *this;
  }
  [[maybe_unused]] iterator operator++(int) {
    auto copy = *this;
    ++(*this);
    return copy;
  }
  [[maybe_unused]] iterator& operator--() {
    --it_;
    return *this;
  }
  [[maybe_unused]] iterator operator--(int) {
    auto copy = *this;
    --(*this);
    return copy;
  }
  iterator& operator+=(difference_type d) {
    it_ += d;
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
  friend iterator operator-(iterator it, const difference_type d) {
    it -= d;
    return it;
  }
  friend iterator operator-(const difference_type d, iterator it) {
    it -= d;
    return it;
  }
  iterator& operator-=(difference_type d) {
    it_ -= d;
    return *this;
  }

  [[maybe_unused]] reference operator[](difference_type d) const {
    return *(*this + d);
  }

  [[maybe_unused]] difference_type operator-(const iterator& x) const {
    return it_ - x.it_;
  }

 private:
  const std::vector<TextLatticeNode*>* it_;
};

static_assert(std::random_access_iterator<
              TextLatticeNodesArrayIterator<TextLatticeNode>>);

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_TEXT_LATTICE_NODES_ARRAY_ITERATOR_H_
