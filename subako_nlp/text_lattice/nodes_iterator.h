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

#ifndef SUBAKO_NLP_TEXT_LATTICE_NODES_ITERATOR_H_
#define SUBAKO_NLP_TEXT_LATTICE_NODES_ITERATOR_H_

#include <cstddef>
#include <iterator>
#include <type_traits>

#include "absl/base/attributes.h"
#include "absl/log/check.h"
#include "absl/types/span.h"
#include "gloop/util/gtl/iterator_range.h"
#include "subako_nlp/text_lattice/nodes_array_iterator.h"

namespace subako_nlp {

template <typename NodeT>
class TextLatticeNodesIterator {
  using NodePtrT = typename std::add_pointer_t<NodeT>;
  using iterator = TextLatticeNodesIterator<NodeT>;

 public:
  using iterator_category = std::bidirectional_iterator_tag;
  using value_type = NodeT;
  using reference = std::add_lvalue_reference_t<value_type>;
  using pointer = std::add_pointer_t<value_type>;
  using difference_type = std::ptrdiff_t;

  TextLatticeNodesIterator() : span_index_(0), node_index_(0) {}

  TextLatticeNodesIterator(
      gtl::iterator_range<TextLatticeNodesArrayIterator<NodeT>> span,
      std::size_t span_index, std::size_t node_index)
      : span_(span), span_index_(span_index), node_index_(node_index) {
    DCHECK_LE(span_index, span.size());
#ifndef NDEBUG
    if (span_index == span.size() - 1)
      DCHECK_LE(node_index, (*(span.begin() + span_index)).size());
#endif
  }

  TextLatticeNodesIterator(const TextLatticeNodesIterator<NodeT>&) = default;

  // non-const to const iterator conversion
  template <typename U = NodeT>
  explicit TextLatticeNodesIterator(
      const TextLatticeNodesIterator<
          std::enable_if_t<std::is_const_v<U>, std::remove_const<U>*>>& other)
      : span_(other.span()),
        span_index_(other.span_index()),
        node_index_(other.nodex_index()) {}

  static iterator begin(
      gtl::iterator_range<TextLatticeNodesArrayIterator<NodeT>> span) {
    // Skip empty spans.
    std::size_t span_index = 0;
    while (span_index + 1 < span.size() &&
           (*(span.begin() + span_index)).empty()) {
      ++span_index;
    }
    return {span, span_index, 0};
  }

  static iterator end(
      gtl::iterator_range<TextLatticeNodesArrayIterator<NodeT>> span) {
    std::size_t span_index, node_index;
    if (span.empty()) {
      span_index = 0;
      node_index = 0;
    } else {
      span_index = span.size() - 1;
      node_index = (*(span.begin() + span_index)).size();
    }
    return {span, span_index, node_index};
  }

  reference operator*() const {
    DCHECK_LT(node_index_, at(span_index_).size());
    return *at(span_index_)[node_index_];
  }

  pointer operator->() const { return at(span_index_)[node_index_]; }

  iterator& operator++() {
    DCHECK_LT(span_index_, span_.size());
    DCHECK_LT(node_index_, at(span_index_).size());
    if (node_index_ + 1 != at(span_index_).size() ||
        span_index_ + 1 == span_.size()) {
      ++(node_index_);
    } else {
      do {
        ++(span_index_);
      } while (span_index_ != span_.size() && at(span_index_).empty());
      if (span_index_ == span_.size()) {
        // end iterator is always {span_.size() - 1, span.back().size()}.
        span_index_ = span_.size() - 1;
        node_index_ = (*(span_.end() - 1)).size();
      } else {
        DCHECK(!at(span_index_).empty());
        node_index_ = 0;
      }
    }
    return *this;
  }

  iterator operator++(int) {
    auto copy = *this;
    ++(*this);
    return copy;
  }

  iterator& operator--() {
    DCHECK(!(span_index_ == 0 && node_index_ == 0));
    if (node_index_ != 0) {
      --node_index_;
    } else {
      do {
        DCHECK_GT(span_index_, 0);
        --span_index_;
      } while (span_index_ != 0 && at(span_index_).empty());
      if (at(span_index_).empty()) {
        node_index_ = 0;
      } else {
        node_index_ = at(span_index_).size() - 1;
      }
    }
    return *this;
  }

  iterator operator--(int) {
    auto copy = *this;
    --(*this);
    return copy;
  }

  bool operator==(const iterator& rhs) const {
    return span_index_ == rhs.span_index_ && node_index_ == rhs.node_index_;
  }

  bool operator!=(const iterator& rhs) const { return !(*this == rhs); }

  [[maybe_unused]] std::size_t span_index() const { return span_index_; }
  [[maybe_unused]] std::size_t node_index() const { return node_index_; }

 private:
  absl::Span<NodeT* const> at(size_t index) const {
    return *(span_.begin() + index);
  }

  gtl::iterator_range<TextLatticeNodesArrayIterator<NodeT>> span_;
  std::size_t span_index_;
  std::size_t node_index_;
};

template <typename NodeT>
class TextLatticeNodesRange {
  using NodePtrT = typename std::add_pointer_t<NodeT>;

 public:
  using iterator = TextLatticeNodesIterator<NodeT>;
  using const_iterator = TextLatticeNodesIterator<const NodeT>;
  using value_type = NodeT;

  explicit TextLatticeNodesRange(
      gtl::iterator_range<TextLatticeNodesArrayIterator<NodeT>> span,
      bool skip_first = false)
      : begin_(iterator::begin(span)), end_(iterator::end(span)) {
    if (skip_first && begin_ != end_) ++begin_;
  }

  iterator begin() const { return begin_; }
  iterator end() const { return end_; }
  bool empty() const { return begin_ == end_; }
  std::size_t size() const { return std::distance(begin_, end_); }

  [[maybe_unused]] const_iterator cbegin() const {
    return const_iterator(begin_);
  }
  [[maybe_unused]] const_iterator cend() const { return const_iterator(end_); }

  [[maybe_unused]] std::reverse_iterator<iterator> rbegin() const {
    return std::reverse_iterator<iterator>(end());
  }
  [[maybe_unused]] std::reverse_iterator<iterator> rend() const {
    return std::reverse_iterator<iterator>(begin());
  }

  [[maybe_unused]] std::reverse_iterator<const_iterator> crbegin() const {
    return std::reverse_iterator<iterator>(cend());
  }
  [[maybe_unused]] std::reverse_iterator<const_iterator> crend() const {
    return std::reverse_iterator<iterator>(begin());
  }

 private:
  TextLatticeNodesIterator<NodeT> begin_;
  TextLatticeNodesIterator<NodeT> end_;
};

// Template deduction guides for constructors:
template <typename NodeT>
explicit TextLatticeNodesRange(
    gtl::iterator_range<TextLatticeNodesArrayIterator<NodeT>>, bool)
    -> TextLatticeNodesRange<NodeT>;

template <typename NodeT>
class ReverseTextLatticeNodesRange {
  using NodePtrT = typename std::add_pointer_t<NodeT>;

 public:
  using iterator = std::reverse_iterator<TextLatticeNodesIterator<NodeT>>;
  using const_iterator =
      std::reverse_iterator<TextLatticeNodesIterator<const NodeT>>;

  explicit ReverseTextLatticeNodesRange(
      gtl::iterator_range<TextLatticeNodesArrayIterator<NodeT>> span,
      bool skip_last = false)
      : range_(span, /*skip_first=*/skip_last) {}

  iterator begin() const { return iterator(range_.end()); }
  iterator end() const { return iterator(range_.begin()); }

  bool empty() const { return range_.empty(); }
  std::size_t size() const { return range_.size(); }

  [[maybe_unused]] const_iterator cbegin() const {
    return const_iterator(range_.end());
  }
  [[maybe_unused]] const_iterator cend() const {
    return const_iterator(range_.begin());
  }

  [[maybe_unused]] TextLatticeNodesIterator<NodeT> rbegin() const {
    return range_.begin();
  }
  [[maybe_unused]] TextLatticeNodesIterator<NodeT> rend() const {
    return range_.end();
  }

  [[maybe_unused]] typename TextLatticeNodesRange<NodePtrT>::const_iterator
  crbegin() const {
    return range_.cbegin();
  }
  [[maybe_unused]] typename TextLatticeNodesRange<NodePtrT>::const_iterator
  crend() const {
    return range_.cend();
  }

 private:
  TextLatticeNodesRange<NodeT> range_;
};

// Template deduction guides for constructors:
template <typename NodeT>
explicit ReverseTextLatticeNodesRange(
    gtl::iterator_range<TextLatticeNodesArrayIterator<NodeT>> span, bool)
    -> ReverseTextLatticeNodesRange<NodeT>;

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_TEXT_LATTICE_NODES_ITERATOR_H_
