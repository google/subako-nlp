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

#ifndef SUBAKO_NLP_UNICODE_UNICODE_STRING_H_
#define SUBAKO_NLP_UNICODE_UNICODE_STRING_H_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ostream>
#include <string>
#include <utility>

#include "absl/log/check.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "gloop/util/gtl/unique_array.h"

namespace subako_nlp {

class UnicodeStringSlice;

// A Unicode string representation that provides byte and codepoint views of
// UTF-8 strings with the ability to cheaply map positions between the
// representations.
//
// Note: Prefer accepting UnicodeStringSlice (below) for function parameters.
// Analogous to absl::string_view or absl::span, UnicodeStringSlice is a view
// into a UnicodeString.
//
// A UnicodeStringSlice can be constructed cheaply from a UnicodeString as
// needed. For example:
//
//   void TakesSlice(const UnicodeStringSlice &s);
//
//   ABSL_ASSIGN_OR_RETURN(UnicodeString my_unicode,
//   UnicodeString::FromUTF8("foo")); TakesSlice(my_unicode); // Fails
//   TakesSlice(UnicodeStringSlice(my_unicode)); // Works
//
class UnicodeString {
 public:
  UnicodeString() = default;

  UnicodeString(const UnicodeString& other)
      : str_(other.str_), num_code_points_(other.num_code_points_) {
    const size_t data_size = other.data_size();
    data_ = gtl::MakeUniqueArrayForOverwrite<uint32_t>(data_size);
    std::memcpy(data_.data(), other.data_.data(), data_size * sizeof(uint32_t));
  }

  UnicodeString(UnicodeString&& other) noexcept = default;

  UnicodeString& operator=(const UnicodeString& other) {
    str_ = other.str_;
    num_code_points_ = other.num_code_points_;
    data_ = gtl::MakeUniqueArrayForOverwrite<uint32_t>(other.data_size());
    std::memcpy(data_.data(), other.data_.data(),
                data_size() * sizeof(uint32_t));
    return *this;
  }

  UnicodeString& operator=(UnicodeString&& other) noexcept = default;

  // Creates a UnicodeString instance of `str`. Returns an error if `str` is not
  // valid UTF-8. The data backing `str` is not owned by the UnicodeString
  // instance and must outlive it.
  static absl::StatusOr<UnicodeString> FromUTF8(absl::string_view str);

  // `UnicodeString` does not own the underlying string, so constructing
  // it from an rvalue is always wrong.
  static absl::StatusOr<UnicodeString> FromUTF8(std::string&& str) = delete;

  // Explicitly deleted `std::string &&` overload above makes the C-string
  // constructor ambiguous without this overload.
  static absl::StatusOr<UnicodeString> FromUTF8(const char* str) {
    return FromUTF8(absl::string_view(str));
  }

  // Returns an error if the given sentence is not well-formed UTF-8.
  // The underlying string data must outlive this `UnicodeString` instance.
  // Invalidates all `UnicodeStringSlice` derived from this `UnicodeString`
  // prior to this call.
  absl::Status Set(absl::string_view str);

  // Returns whether the string is empty (i.e. whether its length is 0).
  bool empty() const { return str_.empty(); }

  // The number of UTF-8 code units (bytes).
  int utf8_size() const { return str_.size(); }

  // The number of code points.
  int size() const { return num_code_points_; }

  // The original UTF-8 string.
  absl::string_view str() const { return str_; }

  // The Unicode code points.
  absl::Span<const char32_t> code_points() const {
    return absl::MakeConstSpan(code_points_data(), num_code_points_);
  }

  // Returns the code point at `index`.
  // `index` is the code point index (not a UTF-8 byte index).
  char32_t code_point(std::size_t index) const {
    DCHECK_LT(index, num_code_points_);
    return code_points_data()[index];
  }

  // Returns the code point at the front as UTF-8.
  //
  // Requires the string to be non-empty.
  absl::string_view utf8_front() const { return utf8_code_point(0); }

  // Returns the code point at the back as UTF-8.
  //
  // Requires the string to be non-empty.
  absl::string_view utf8_back() const { return utf8_code_point(size() - 1); }

  // Returns the code point at `index` as UTF-8.
  // `index` is the code point index (not a UTF-8 byte index).
  absl::string_view utf8_code_point(std::size_t index) const {
    return utf8_slice(index, index + 1);
  }

  // A mapping from UTF-8 indexes to their corresponding code point index.
  // NOTE: Includes an element mapping utf8_size() to size(), which may be 1
  // more than you expect. If you want to know the number of bytes in this
  // instance call utf8_size().
  absl::Span<const uint32_t> utf8_to_code_point_indices() const {
    return absl::MakeConstSpan(utf8_to_code_point_indices_data(),
                               str_.size() + 1);
  }

  // Converts a UTF-8 index to a code point index.
  // Requires: `index` <= `utf8_size()`.
  uint32_t utf8_to_code_point_index(std::size_t index) const {
    DCHECK_LE(index, str_.size());
    return utf8_to_code_point_indices_data()[index];
  }

  // A mapping from code point indexes to their corresponding UTF-8 index.
  // NOTE: Includes an element mapping size() to utf8_size(), which may be 1
  // more than you expect. If you want to know the number of code points in this
  // instance call size().
  absl::Span<const uint32_t> code_point_to_utf8_indices() const {
    return absl::MakeConstSpan(code_point_to_utf8_indices_data(),
                               num_code_points_ + 1);
  }

  // Converts a code point index to a UTF-8 index.
  // Requires: `index` <= `size()`.
  uint32_t code_point_to_utf8_index(std::size_t index) const {
    DCHECK_LE(index, num_code_points_);
    return code_point_to_utf8_indices_data()[index];
  }

  // The code point substring [begin, end).
  UnicodeStringSlice slice(std::size_t begin, std::size_t end) const;

  // The code point substring from `begin` until the end of the string.
  UnicodeStringSlice slice(std::size_t begin) const;

  // Returns the substring at the span of [begin, end) in UTF-8.
  // `begin` and `end` are the code point indices (not UTF-8 byte indices).
  absl::string_view utf8_slice(std::size_t begin, std::size_t end) const {
    DCHECK_LE(begin, end);
    DCHECK_LE(end, num_code_points_);
    const std::size_t utf8_begin = code_point_to_utf8_indices_data()[begin];
    const std::size_t utf8_end = code_point_to_utf8_indices_data()[end];
    return absl::string_view(str_.data() + utf8_begin, utf8_end - utf8_begin);
  }

  // The UTF-8 substring from `begin` until the end of the string.
  absl::string_view utf8_slice(std::size_t begin) const {
    DCHECK_LE(begin, num_code_points_);
    const std::size_t begin_utf8 = code_point_to_utf8_indices_data()[begin];
    return absl::string_view(str_.data() + begin_utf8,
                             str_.size() - begin_utf8);
  }

  // Clears this `UnicodeString`.
  // Invalidates all `UnicodeStringSlice` derived from this `UnicodeString`
  // prior to this call.
  void clear();

 private:
  UnicodeString(absl::string_view str, size_t num_code_points,
                gtl::UniqueArray<uint32_t>&& data)
      : str_(str), num_code_points_(num_code_points), data_(std::move(data)) {}

  const char32_t* code_points_data() const {
    return reinterpret_cast<const char32_t*>(data_.data());
  }

  const uint32_t* utf8_to_code_point_indices_data() const {
    return data_.data() + num_code_points_;
  }

  const uint32_t* code_point_to_utf8_indices_data() const {
    return data_.data() + num_code_points_ + str_.size() + 1;
  }

  size_t data_size() const { return 2 * num_code_points_ + str_.size() + 2; }

  absl::string_view str_;
  uint32_t num_code_points_ = 0;

  // Layout:
  // code points: `char32_t[num_code_points_]`
  // UTF-8 to code point indices: `uint32_t[str_.size() + 1]`.
  // code point to UTF-8: `uint32_t[num_code_points_ + 1]`.
  gtl::UniqueArray<uint32_t> data_;

  friend class UnicodeStringSlice;
};

// A meta-UnicodeString that doesn't own its contents. Analogous to
// absl::string_view/absl::Span.
class UnicodeStringSlice {
 public:
  UnicodeStringSlice() noexcept = default;

  UnicodeStringSlice(const UnicodeString& src, std::size_t begin,
                     std::size_t size)
      : str_(src.str_.data()),
        code_points_(src.code_points_data()),
        code_point_to_utf8_indices_(src.code_point_to_utf8_indices_data()),
        offset_(begin),
        utf8_offset_(src.code_point_to_utf8_indices_data()[begin]),
        size_(size),
        utf8_to_code_point_indices_(src.utf8_to_code_point_indices_data()),
        utf8_size_(code_point_to_utf8_indices_[begin + size] -
                   code_point_to_utf8_indices_[begin]) {}

  explicit UnicodeStringSlice(const UnicodeString& src, std::size_t begin = 0)
      : UnicodeStringSlice(src, begin, src.size() - begin) {}

  // Returns whether the string slice is empty (i.e. whether its length is 0).
  bool empty() const { return size_ == 0; }

  // The number of UTF-8 code units (bytes).
  int utf8_size() const { return utf8_size_; }

  // The number of code points.
  int size() const { return size_; }

  // The original UTF-8 string.
  absl::string_view str() const {
    return absl::string_view{str_ + utf8_offset_, utf8_size_};
  }

  // The Unicode code points.
  absl::Span<const char32_t> code_points() const {
    return absl::MakeConstSpan(code_points_ + offset_, size_);
  }

  // Returns the code point at `index`.
  // `index` is the code point index (not a UTF-8 byte index).
  char32_t code_point(std::size_t index) const {
    DCHECK_LT(index, size_);
    return code_points_[offset_ + index];
  }

  // Returns the code point at `index` as UTF-8.
  // `index` is the code point index (not a UTF-8 byte index).
  absl::string_view utf8_code_point(std::size_t index) const {
    return utf8_slice(index, index + 1);
  }

  // Converts a UTF-8 index to a code point index.
  // Requires: `index` <= `utf8_size()`.
  std::size_t utf8_to_code_point_index(std::size_t index) const {
    DCHECK_LE(index, utf8_size_);
    return utf8_to_code_point_indices_[utf8_offset_ + index] - offset_;
  }

  // Converts a code point index to a UTF-8 index.
  // Requires: `index` <= `size()`.
  std::size_t code_point_to_utf8_index(std::size_t index) const {
    DCHECK_LE(index, size_);
    return code_point_to_utf8_indices_[offset_ + index] - utf8_offset_;
  }

  // The code point substring [begin, end).
  UnicodeStringSlice slice(std::size_t begin, std::size_t end) const {
    DCHECK_LE(begin, end);
    DCHECK_LE(end, size_);
    const std::size_t utf8_begin = code_point_to_utf8_indices_[offset_ + begin];
    const std::size_t utf8_end = code_point_to_utf8_indices_[offset_ + end];
    return UnicodeStringSlice{str_,
                              code_points_,
                              code_point_to_utf8_indices_,
                              offset_ + begin,
                              utf8_begin,
                              end - begin,
                              utf8_to_code_point_indices_,
                              utf8_end - utf8_begin};
  }

  // The code point substring from `begin` until the end of the string.
  UnicodeStringSlice slice(std::size_t begin) const {
    return slice(begin, size());
  }

  // Returns the substring at the span of [begin, end) in UTF-8.
  // `begin` and `end` are the code point indices (not UTF-8 byte indices).
  absl::string_view utf8_slice(std::size_t begin, std::size_t end) const {
    DCHECK_LE(begin, end);
    DCHECK_LE(end, size_);
    const std::size_t utf8_begin = code_point_to_utf8_indices_[offset_ + begin];
    const std::size_t utf8_end = code_point_to_utf8_indices_[offset_ + end];
    return absl::string_view{str_ + utf8_begin, utf8_end - utf8_begin};
  }

  // The UTF-8 substring from `begin` until the end of the string.
  absl::string_view utf8_slice(std::size_t begin) const {
    DCHECK_LE(begin, size_);
    const std::size_t utf8_begin = code_point_to_utf8_indices_[offset_ + begin];
    return absl::string_view{str_ + utf8_begin,
                             utf8_size_ - (utf8_begin - utf8_offset_)};
  }

  // Returns the code point at the front as UTF-8.
  //
  // Requires the slice to be non-empty.
  absl::string_view utf8_front() const { return utf8_code_point(0); }

  // Returns the code point at the back as UTF-8.
  //
  // Requires the slice to be non-empty.
  absl::string_view utf8_back() const { return utf8_code_point(size() - 1); }

 private:
  UnicodeStringSlice(const char* str, const char32_t* code_points,
                     const uint32_t* code_point_to_utf8_indices,
                     std::size_t offset, std::size_t utf8_offset,
                     std::size_t size,
                     const uint32_t* utf8_to_code_point_indices,
                     std::size_t utf8_size)
      : str_(str),
        code_points_(code_points),
        code_point_to_utf8_indices_(code_point_to_utf8_indices),
        offset_(offset),
        utf8_offset_(utf8_offset),
        size_(size),
        utf8_to_code_point_indices_(utf8_to_code_point_indices),
        utf8_size_(utf8_size) {}

  // Non-const fields so that we can have an assignment operator.

  const char* str_ = nullptr;
  const char32_t* code_points_ = nullptr;
  const uint32_t* code_point_to_utf8_indices_ = nullptr;
  // Offset of this slice with respect to `code_points_`.
  std::size_t offset_ = 0;
  // Offset of this slice with respect to `str_`.
  std::size_t utf8_offset_ = 0;
  std::size_t size_ = 0;
  const uint32_t* utf8_to_code_point_indices_ = nullptr;
  std::size_t utf8_size_ = 0;
};

inline UnicodeStringSlice UnicodeString::slice(std::size_t begin,
                                               std::size_t end) const {
  return UnicodeStringSlice{*this}.slice(begin, end);
}

inline UnicodeStringSlice UnicodeString::slice(std::size_t begin) const {
  return slice(begin, size());
}

std::ostream& operator<<(std::ostream& os, const UnicodeString& us);

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_UNICODE_UNICODE_STRING_H_
