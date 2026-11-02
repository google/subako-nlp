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

#ifndef SUBAKO_NLP_UNICODE_UTF8_CODE_POINT_ITERATOR_H_
#define SUBAKO_NLP_UNICODE_UTF8_CODE_POINT_ITERATOR_H_

#include <cstddef>
#include <iterator>
#include <utility>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"

namespace subako_nlp {

// A bidirectional iterator over the Unicode code points of a UTF-8 string that
// assumes the input is structurally valid UTF-8.
class UnsafeUtf8CodePointIterator {
 public:
  using iterator_category = std::bidirectional_iterator_tag;
  using iterator_concept = std::bidirectional_iterator_tag;
  using value_type = char32_t;
  using difference_type = std::ptrdiff_t;
  using pointer = void;
  using reference = char32_t;

  UnsafeUtf8CodePointIterator() = default;

  // Constructs an iterator pointing to the beginning of `utf8_str`.
  explicit UnsafeUtf8CodePointIterator(absl::string_view utf8_str);

  // Constructs an iterator pointing to `ptr` within `utf8_str`.
  // Requires: `utf8_str.data() <= ptr && ptr <= utf8_str.data() +
  // utf8_str.size()`.
  UnsafeUtf8CodePointIterator(absl::string_view utf8_str, const char* ptr);

  // Constructs an iterator pointing to `byte_offset` within `utf8_str`.
  // Requires: `byte_offset <= utf8_str.size()`.
  UnsafeUtf8CodePointIterator(absl::string_view utf8_str,
                              std::size_t byte_offset);

  // Constructs an iterator pointing to `ptr` within `[begin, end]`.
  // Requires: `begin <= ptr && ptr <= end`.
  UnsafeUtf8CodePointIterator(const char* begin, const char* ptr,
                              const char* end);

  // Factory methods for begin and end iterators.
  static UnsafeUtf8CodePointIterator Begin(absl::string_view utf8_str);
  static UnsafeUtf8CodePointIterator End(absl::string_view utf8_str);

  // Lowercase aliases for Begin and End.
  static UnsafeUtf8CodePointIterator begin(absl::string_view utf8_str) {
    return Begin(utf8_str);
  }
  static UnsafeUtf8CodePointIterator end(absl::string_view utf8_str) {
    return End(utf8_str);
  }

  // Dereferences the iterator to obtain the current Unicode code point.
  // Input must be structurally valid UTF-8.
  // Requires: iterator is not at end.
  char32_t operator*() const;

  // Advances to the next code point.
  // Requires: iterator is not at end.
  UnsafeUtf8CodePointIterator& operator++();
  UnsafeUtf8CodePointIterator operator++(int) {
    UnsafeUtf8CodePointIterator copy = *this;
    ++(*this);
    return copy;
  }

  // Retreats to the previous code point.
  // Requires: iterator is not at begin.
  UnsafeUtf8CodePointIterator& operator--();
  UnsafeUtf8CodePointIterator operator--(int) {
    UnsafeUtf8CodePointIterator copy = *this;
    --(*this);
    return copy;
  }

  // Returns the current code point as a `char32_t` and the UTF-8 byte slice
  // corresponding to it.
  // Requires: iterator is not at end.
  [[nodiscard]] std::pair<char32_t, absl::string_view> Decode() const;

  // Returns the UTF-8 byte slice corresponding to the current code point.
  // Requires: iterator is not at end.
  [[nodiscard]] absl::string_view utf8() const;

  // Returns the byte size of the current code point (1 to 4).
  // Requires: iterator is not at end.
  [[nodiscard]] std::size_t utf8_size() const;

  // Returns the underlying pointer to the position in the UTF-8 string.
  [[nodiscard]] const char* ptr() const { return ptr_; }

  friend bool operator==(const UnsafeUtf8CodePointIterator& lhs,
                         const UnsafeUtf8CodePointIterator& rhs) {
    return lhs.ptr_ == rhs.ptr_;
  }
  friend bool operator!=(const UnsafeUtf8CodePointIterator& lhs,
                         const UnsafeUtf8CodePointIterator& rhs) {
    return !(lhs == rhs);
  }
  friend bool operator<(const UnsafeUtf8CodePointIterator& lhs,
                        const UnsafeUtf8CodePointIterator& rhs) {
    return lhs.ptr_ < rhs.ptr_;
  }
  friend bool operator<=(const UnsafeUtf8CodePointIterator& lhs,
                         const UnsafeUtf8CodePointIterator& rhs) {
    return !(rhs < lhs);
  }
  friend bool operator>(const UnsafeUtf8CodePointIterator& lhs,
                        const UnsafeUtf8CodePointIterator& rhs) {
    return rhs < lhs;
  }
  friend bool operator>=(const UnsafeUtf8CodePointIterator& lhs,
                         const UnsafeUtf8CodePointIterator& rhs) {
    return !(lhs < rhs);
  }

 private:
  const char* ptr_ = nullptr;
  const char* begin_ = nullptr;
  const char* end_ = nullptr;
};

// A bidirectional iterator over the Unicode code points of a UTF-8 string that
// validates UTF-8 and yields `absl::StatusOr<char32_t>`.
class Utf8CodePointIterator {
 public:
  using iterator_category = std::bidirectional_iterator_tag;
  using iterator_concept = std::bidirectional_iterator_tag;
  using value_type = absl::StatusOr<char32_t>;
  using difference_type = std::ptrdiff_t;
  using pointer = void;
  using reference = absl::StatusOr<char32_t>;

  Utf8CodePointIterator() = default;

  // Constructs an iterator pointing to the beginning of `utf8_str`.
  explicit Utf8CodePointIterator(absl::string_view utf8_str);

  // Constructs an iterator pointing to `ptr` within `utf8_str`.
  // Requires: `utf8_str.data() <= ptr && ptr <= utf8_str.data() +
  // utf8_str.size()`.
  Utf8CodePointIterator(absl::string_view utf8_str, const char* ptr);

  // Constructs an iterator pointing to `byte_offset` within `utf8_str`.
  // Requires: `byte_offset <= utf8_str.size()`.
  Utf8CodePointIterator(absl::string_view utf8_str, std::size_t byte_offset);

  // Constructs an iterator pointing to `ptr` within `[begin, end]`.
  // Requires: `begin <= ptr && ptr <= end`.
  Utf8CodePointIterator(const char* begin, const char* ptr, const char* end);

  // Factory methods for begin and end iterators.
  static Utf8CodePointIterator Begin(absl::string_view utf8_str);
  static Utf8CodePointIterator End(absl::string_view utf8_str);

  // Lowercase aliases for Begin and End.
  static Utf8CodePointIterator begin(absl::string_view utf8_str) {
    return Begin(utf8_str);
  }
  static Utf8CodePointIterator end(absl::string_view utf8_str) {
    return End(utf8_str);
  }

  // Dereferences the iterator to obtain the current Unicode code point.
  // Returns an error if the byte sequence is invalid UTF-8.
  // Requires: iterator is not at end.
  absl::StatusOr<char32_t> operator*() const;

  // Advances to the next code point.
  // On invalid UTF-8, advances by 1 byte.
  // Requires: iterator is not at end.
  Utf8CodePointIterator& operator++();
  Utf8CodePointIterator operator++(int) {
    Utf8CodePointIterator copy = *this;
    ++(*this);
    return copy;
  }

  // Retreats to the previous code point.
  // On invalid UTF-8, retreats by 1 byte.
  // Requires: iterator is not at begin.
  Utf8CodePointIterator& operator--();
  Utf8CodePointIterator operator--(int) {
    Utf8CodePointIterator copy = *this;
    --(*this);
    return copy;
  }

  // Dereferences the iterator to obtain the current Unicode code point and the
  // UTF-8 byte slice corresponding to it.
  // Returns an error if the byte sequence is invalid UTF-8.
  // Requires: iterator is not at end.
  absl::StatusOr<std::pair<char32_t, absl::string_view>> Decode() const;

  // Returns the UTF-8 byte slice corresponding to the current code point,
  // or an error if the byte sequence is invalid UTF-8.
  // Requires: iterator is not at end.
  absl::StatusOr<absl::string_view> utf8() const;

  // Returns the byte size of the current code point (1 to 4),
  // or an error if the byte sequence is invalid UTF-8.
  // Requires: iterator is not at end.
  absl::StatusOr<std::size_t> utf8_size() const;

  // Returns the underlying pointer to the position in the UTF-8 string.
  [[nodiscard]] const char* ptr() const { return ptr_; }

  friend bool operator==(const Utf8CodePointIterator& lhs,
                         const Utf8CodePointIterator& rhs) {
    return lhs.ptr_ == rhs.ptr_;
  }
  friend bool operator!=(const Utf8CodePointIterator& lhs,
                         const Utf8CodePointIterator& rhs) {
    return !(lhs == rhs);
  }
  friend bool operator<(const Utf8CodePointIterator& lhs,
                        const Utf8CodePointIterator& rhs) {
    return lhs.ptr_ < rhs.ptr_;
  }
  friend bool operator<=(const Utf8CodePointIterator& lhs,
                         const Utf8CodePointIterator& rhs) {
    return !(rhs < lhs);
  }
  friend bool operator>(const Utf8CodePointIterator& lhs,
                        const Utf8CodePointIterator& rhs) {
    return rhs < lhs;
  }
  friend bool operator>=(const Utf8CodePointIterator& lhs,
                         const Utf8CodePointIterator& rhs) {
    return !(lhs < rhs);
  }

 private:
  const char* ptr_ = nullptr;
  const char* begin_ = nullptr;
  const char* end_ = nullptr;
};

static_assert(std::bidirectional_iterator<Utf8CodePointIterator>);

// A lightweight range representing a sequence of UTF-8 code points using
// UnsafeUtf8CodePointIterator.
class UnsafeUtf8CodePoints {
 public:
  explicit UnsafeUtf8CodePoints(absl::string_view utf8_str) : str_(utf8_str) {}

  [[nodiscard]] UnsafeUtf8CodePointIterator begin() const {
    return UnsafeUtf8CodePointIterator::Begin(str_);
  }
  [[nodiscard]] UnsafeUtf8CodePointIterator end() const {
    return UnsafeUtf8CodePointIterator::End(str_);
  }
  [[nodiscard]] std::reverse_iterator<UnsafeUtf8CodePointIterator> rbegin()
      const {
    return std::make_reverse_iterator(end());
  }
  [[nodiscard]] std::reverse_iterator<UnsafeUtf8CodePointIterator> rend()
      const {
    return std::make_reverse_iterator(begin());
  }

  [[nodiscard]] bool empty() const { return str_.empty(); }
  [[nodiscard]] absl::string_view str() const { return str_; }

 private:
  absl::string_view str_;
};

// A lightweight range representing a sequence of UTF-8 code points using
// Utf8CodePointIterator.
class Utf8CodePoints {
 public:
  explicit Utf8CodePoints(absl::string_view utf8_str) : str_(utf8_str) {}

  [[nodiscard]] Utf8CodePointIterator begin() const {
    return Utf8CodePointIterator::Begin(str_);
  }
  [[nodiscard]] Utf8CodePointIterator end() const {
    return Utf8CodePointIterator::End(str_);
  }
  [[nodiscard]] std::reverse_iterator<Utf8CodePointIterator> rbegin() const {
    return std::make_reverse_iterator(end());
  }
  [[nodiscard]] std::reverse_iterator<Utf8CodePointIterator> rend() const {
    return std::make_reverse_iterator(begin());
  }

  [[nodiscard]] bool empty() const { return str_.empty(); }
  [[nodiscard]] absl::string_view str() const { return str_; }

 private:
  absl::string_view str_;
};

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_UNICODE_UTF8_CODE_POINT_ITERATOR_H_
