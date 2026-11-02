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

#include "subako_nlp/unicode/utf8_code_point_iterator.h"

#include <cstddef>
#include <utility>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "subako_nlp/unicode/utf8_decode.h"

namespace subako_nlp {

namespace {

const char* SafeEnd(absl::string_view str) {
  return str.empty() ? str.data() : str.data() + str.size();
}

}  // namespace

UnsafeUtf8CodePointIterator::UnsafeUtf8CodePointIterator(
    absl::string_view utf8_str)
    : ptr_(utf8_str.data()), begin_(utf8_str.data()), end_(SafeEnd(utf8_str)) {}

UnsafeUtf8CodePointIterator::UnsafeUtf8CodePointIterator(
    absl::string_view utf8_str, const char* ptr)
    : ptr_(ptr), begin_(utf8_str.data()), end_(SafeEnd(utf8_str)) {
  DCHECK_GE(ptr_, begin_);
  DCHECK_LE(ptr_, end_);
}

UnsafeUtf8CodePointIterator::UnsafeUtf8CodePointIterator(
    absl::string_view utf8_str, std::size_t byte_offset)
    : ptr_(utf8_str.data() == nullptr ? nullptr
                                      : utf8_str.data() + byte_offset),
      begin_(utf8_str.data()),
      end_(SafeEnd(utf8_str)) {
  DCHECK_LE(byte_offset, utf8_str.size());
}

UnsafeUtf8CodePointIterator::UnsafeUtf8CodePointIterator(const char* begin,
                                                         const char* ptr,
                                                         const char* end)
    : ptr_(ptr), begin_(begin), end_(end) {
  DCHECK_GE(ptr_, begin_);
  DCHECK_LE(ptr_, end_);
}

UnsafeUtf8CodePointIterator UnsafeUtf8CodePointIterator::Begin(
    absl::string_view utf8_str) {
  return UnsafeUtf8CodePointIterator(utf8_str, static_cast<std::size_t>(0));
}

UnsafeUtf8CodePointIterator UnsafeUtf8CodePointIterator::End(
    absl::string_view utf8_str) {
  return UnsafeUtf8CodePointIterator(utf8_str, utf8_str.size());
}

char32_t UnsafeUtf8CodePointIterator::operator*() const {
  DCHECK(ptr_ != nullptr);
  DCHECK(end_ != nullptr);
  DCHECK_LT(ptr_, end_);
  return UnsafeFirstUtf8CodePoint(absl::string_view(ptr_, end_ - ptr_));
}

UnsafeUtf8CodePointIterator& UnsafeUtf8CodePointIterator::operator++() {
  DCHECK(ptr_ != nullptr);
  DCHECK(end_ != nullptr);
  DCHECK_LT(ptr_, end_);
  ptr_ += FirstUtf8CodePointLen(ptr_);
  return *this;
}

UnsafeUtf8CodePointIterator& UnsafeUtf8CodePointIterator::operator--() {
  DCHECK(ptr_ != nullptr);
  DCHECK(begin_ != nullptr);
  DCHECK_GT(ptr_, begin_);
  const std::size_t start =
      UnsafeLastUtf8CodePointStart(absl::string_view(begin_, ptr_ - begin_));
  ptr_ = begin_ + start;
  return *this;
}

std::pair<char32_t, absl::string_view> UnsafeUtf8CodePointIterator::Decode()
    const {
  DCHECK(ptr_ != nullptr);
  DCHECK(end_ != nullptr);
  DCHECK_LT(ptr_, end_);
  std::size_t len;
  const char32_t cp = DecodeUtf8(absl::string_view(ptr_, end_ - ptr_), &len);
  return std::make_pair(cp, absl::string_view(ptr_, len));
}

absl::string_view UnsafeUtf8CodePointIterator::utf8() const {
  DCHECK(ptr_ != nullptr);
  DCHECK(end_ != nullptr);
  DCHECK_LT(ptr_, end_);
  return absl::string_view(ptr_, FirstUtf8CodePointLen(ptr_));
}

std::size_t UnsafeUtf8CodePointIterator::utf8_size() const {
  DCHECK(ptr_ != nullptr);
  DCHECK(end_ != nullptr);
  DCHECK_LT(ptr_, end_);
  return FirstUtf8CodePointLen(ptr_);
}

Utf8CodePointIterator::Utf8CodePointIterator(absl::string_view utf8_str)
    : ptr_(utf8_str.data()), begin_(utf8_str.data()), end_(SafeEnd(utf8_str)) {}

Utf8CodePointIterator::Utf8CodePointIterator(absl::string_view utf8_str,
                                             const char* ptr)
    : ptr_(ptr), begin_(utf8_str.data()), end_(SafeEnd(utf8_str)) {
  DCHECK_GE(ptr_, begin_);
  DCHECK_LE(ptr_, end_);
}

Utf8CodePointIterator::Utf8CodePointIterator(absl::string_view utf8_str,
                                             std::size_t byte_offset)
    : ptr_(utf8_str.data() == nullptr ? nullptr
                                      : utf8_str.data() + byte_offset),
      begin_(utf8_str.data()),
      end_(SafeEnd(utf8_str)) {
  DCHECK_LE(byte_offset, utf8_str.size());
}

Utf8CodePointIterator::Utf8CodePointIterator(const char* begin, const char* ptr,
                                             const char* end)
    : ptr_(ptr), begin_(begin), end_(end) {
  DCHECK_GE(ptr_, begin_);
  DCHECK_LE(ptr_, end_);
}

Utf8CodePointIterator Utf8CodePointIterator::Begin(absl::string_view utf8_str) {
  return Utf8CodePointIterator(utf8_str, static_cast<std::size_t>(0));
}

Utf8CodePointIterator Utf8CodePointIterator::End(absl::string_view utf8_str) {
  return Utf8CodePointIterator(utf8_str, utf8_str.size());
}

absl::StatusOr<char32_t> Utf8CodePointIterator::operator*() const {
  DCHECK(ptr_ != nullptr);
  DCHECK(end_ != nullptr);
  DCHECK_LT(ptr_, end_);
  char32_t cp;
  std::size_t len;
  if (!DecodeUtf8(absl::string_view(ptr_, end_ - ptr_), &cp, &len)) {
    return absl::InvalidArgumentError("Invalid UTF-8");
  }
  return cp;
}

Utf8CodePointIterator& Utf8CodePointIterator::operator++() {
  DCHECK(ptr_ != nullptr);
  DCHECK(end_ != nullptr);
  DCHECK_LT(ptr_, end_);
  char32_t cp;
  std::size_t len;
  if (!DecodeUtf8(absl::string_view(ptr_, end_ - ptr_), &cp, &len)) {
    ptr_ += 1;
  } else {
    ptr_ += len;
  }
  return *this;
}

Utf8CodePointIterator& Utf8CodePointIterator::operator--() {
  DCHECK(ptr_ != nullptr);
  DCHECK(begin_ != nullptr);
  DCHECK_GT(ptr_, begin_);
  char32_t cp;
  std::size_t len;
  if (!DecodeLastUtf8(absl::string_view(begin_, ptr_ - begin_), &cp, &len)) {
    ptr_ -= 1;
  } else {
    ptr_ -= len;
  }
  return *this;
}

absl::StatusOr<std::pair<char32_t, absl::string_view>>
Utf8CodePointIterator::Decode() const {
  DCHECK(ptr_ != nullptr);
  DCHECK(end_ != nullptr);
  DCHECK_LT(ptr_, end_);
  char32_t cp;
  std::size_t len;
  if (!DecodeUtf8(absl::string_view(ptr_, end_ - ptr_), &cp, &len)) {
    return absl::InvalidArgumentError("Invalid UTF-8");
  }
  return std::make_pair(cp, absl::string_view(ptr_, len));
}

absl::StatusOr<absl::string_view> Utf8CodePointIterator::utf8() const {
  DCHECK(ptr_ != nullptr);
  DCHECK(end_ != nullptr);
  DCHECK_LT(ptr_, end_);
  char32_t cp;
  std::size_t len;
  if (!DecodeUtf8(absl::string_view(ptr_, end_ - ptr_), &cp, &len)) {
    return absl::InvalidArgumentError("Invalid UTF-8");
  }
  return absl::string_view(ptr_, len);
}

absl::StatusOr<std::size_t> Utf8CodePointIterator::utf8_size() const {
  DCHECK(ptr_ != nullptr);
  DCHECK(end_ != nullptr);
  DCHECK_LT(ptr_, end_);
  char32_t cp;
  std::size_t len;
  if (!DecodeUtf8(absl::string_view(ptr_, end_ - ptr_), &cp, &len)) {
    return absl::InvalidArgumentError("Invalid UTF-8");
  }
  return len;
}

}  // namespace subako_nlp
