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

#ifndef SUBAKO_NLP_UNICODE_UTF8_SEGMENT_BY_PREDICATE_ITERATOR_H_
#define SUBAKO_NLP_UNICODE_UTF8_SEGMENT_BY_PREDICATE_ITERATOR_H_

#include <cstddef>
#include <iterator>
#include <optional>
#include <utility>

#include "absl/functional/function_ref.h"
#include "absl/strings/string_view.h"

namespace subako_nlp {

// An input iterator over consecutive substrings of a UTF-8 string where each
// substring is the longest sequence of code points for which `predicate`
// evaluates to the same boolean value.
//
// Yields `std::pair<absl::string_view, bool>` where `.first` is the segment and
// `.second` is the boolean value of `predicate` for the code points in that
// segment.
class Utf8SegmentByPredicateIterator {
 public:
  using iterator_category = std::input_iterator_tag;
  using iterator_concept = std::input_iterator_tag;
  using value_type = std::pair<absl::string_view, bool>;
  using difference_type = std::ptrdiff_t;
  using pointer = void;
  using reference = std::pair<absl::string_view, bool>;

  Utf8SegmentByPredicateIterator() = default;

  // Constructs an iterator pointing to the first segment of `utf8_str`.
  Utf8SegmentByPredicateIterator(absl::string_view utf8_str,
                                 absl::FunctionRef<bool(char32_t)> predicate);

  // Factory methods for begin and end iterators.
  static Utf8SegmentByPredicateIterator Begin(
      absl::string_view utf8_str, absl::FunctionRef<bool(char32_t)> predicate);
  static Utf8SegmentByPredicateIterator End();
  static Utf8SegmentByPredicateIterator End(absl::string_view utf8_str);

  // Lowercase aliases for Begin and End.
  static Utf8SegmentByPredicateIterator begin(
      absl::string_view utf8_str, absl::FunctionRef<bool(char32_t)> predicate) {
    return Begin(utf8_str, predicate);
  }
  static Utf8SegmentByPredicateIterator end() { return End(); }
  static Utf8SegmentByPredicateIterator end(absl::string_view utf8_str) {
    return End(utf8_str);
  }

  // Dereferences the iterator to obtain the current segment.
  // Requires: iterator is not at end.
  std::pair<absl::string_view, bool> operator*() const;

  // Advances to the next segment.
  // Requires: iterator is not at end.
  Utf8SegmentByPredicateIterator& operator++();
  Utf8SegmentByPredicateIterator operator++(int) {
    Utf8SegmentByPredicateIterator copy = *this;
    ++(*this);
    return copy;
  }

  // Returns the UTF-8 byte slice corresponding to the current segment.
  // Requires: iterator is not at end.
  absl::string_view utf8() const;

  // Returns the byte size of the current segment.
  // Requires: iterator is not at end.
  std::size_t utf8_size() const;

  // Returns whether the predicate holds for the current segment.
  // Requires: iterator is not at end.
  bool predicate_result() const;

  friend bool operator==(const Utf8SegmentByPredicateIterator& lhs,
                         const Utf8SegmentByPredicateIterator& rhs);
  friend bool operator!=(const Utf8SegmentByPredicateIterator& lhs,
                         const Utf8SegmentByPredicateIterator& rhs) {
    return !(lhs == rhs);
  }

 private:
  void Advance();

  absl::string_view remaining_;
  std::pair<absl::string_view, bool> current_{};
  std::optional<absl::FunctionRef<bool(char32_t)>> predicate_;
  bool is_end_ = true;
};

static_assert(std::input_iterator<Utf8SegmentByPredicateIterator>);

// A lightweight range representing a sequence of UTF-8 segments partitioned by
// `predicate`.
template <typename Predicate = absl::FunctionRef<bool(char32_t)>>
class Utf8SegmentsByPredicate {
 public:
  Utf8SegmentsByPredicate(absl::string_view utf8_str, Predicate predicate)
      : str_(utf8_str), predicate_(std::move(predicate)) {}

  [[nodiscard]] Utf8SegmentByPredicateIterator begin() const {
    return Utf8SegmentByPredicateIterator::Begin(str_, predicate_);
  }
  [[nodiscard]] Utf8SegmentByPredicateIterator end() const {
    return Utf8SegmentByPredicateIterator::End();
  }

  [[nodiscard]] bool empty() const { return str_.empty(); }
  [[nodiscard]] absl::string_view str() const { return str_; }

 private:
  absl::string_view str_;
  Predicate predicate_;
};

template <typename Predicate>
Utf8SegmentsByPredicate(absl::string_view, Predicate)
    -> Utf8SegmentsByPredicate<Predicate>;

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_UNICODE_UTF8_SEGMENT_BY_PREDICATE_ITERATOR_H_
