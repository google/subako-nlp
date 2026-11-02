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

#include "subako_nlp/unicode/utf8_segment_by_predicate_iterator.h"

#include <cstddef>
#include <utility>

#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/strings/string_view.h"
#include "subako_nlp/unicode/utf8_decode.h"

namespace subako_nlp {

Utf8SegmentByPredicateIterator::Utf8SegmentByPredicateIterator(
    absl::string_view utf8_str, absl::FunctionRef<bool(char32_t)> predicate)
    : remaining_(utf8_str), predicate_(predicate), is_end_(false) {
  Advance();
}

Utf8SegmentByPredicateIterator Utf8SegmentByPredicateIterator::Begin(
    absl::string_view utf8_str, absl::FunctionRef<bool(char32_t)> predicate) {
  return Utf8SegmentByPredicateIterator(utf8_str, predicate);
}

Utf8SegmentByPredicateIterator Utf8SegmentByPredicateIterator::End() {
  return Utf8SegmentByPredicateIterator();
}

Utf8SegmentByPredicateIterator Utf8SegmentByPredicateIterator::End(
    absl::string_view /*utf8_str*/) {
  return Utf8SegmentByPredicateIterator();
}

std::pair<absl::string_view, bool> Utf8SegmentByPredicateIterator::operator*()
    const {
  DCHECK(!is_end_);
  return current_;
}

absl::string_view Utf8SegmentByPredicateIterator::utf8() const {
  DCHECK(!is_end_);
  return current_.first;
}

std::size_t Utf8SegmentByPredicateIterator::utf8_size() const {
  DCHECK(!is_end_);
  return current_.first.size();
}

bool Utf8SegmentByPredicateIterator::predicate_result() const {
  DCHECK(!is_end_);
  return current_.second;
}

Utf8SegmentByPredicateIterator& Utf8SegmentByPredicateIterator::operator++() {
  DCHECK(!is_end_);
  Advance();
  return *this;
}

void Utf8SegmentByPredicateIterator::Advance() {
  if (remaining_.empty()) {
    is_end_ = true;
    current_ = {absl::string_view(), false};
    return;
  }
  DCHECK(predicate_.has_value());
  std::size_t mblen = 0;
  char32_t c = DecodeUtf8(remaining_, &mblen);
  const bool current_state = (*predicate_)(c);
  const char* segment_start = remaining_.data();
  std::size_t segment_len = mblen;
  remaining_.remove_prefix(mblen);

  while (!remaining_.empty()) {
    c = DecodeUtf8(remaining_, &mblen);
    const bool state = (*predicate_)(c);
    if (state != current_state) {
      break;
    }
    segment_len += mblen;
    remaining_.remove_prefix(mblen);
  }
  current_ = {absl::string_view(segment_start, segment_len), current_state};
}

bool operator==(const Utf8SegmentByPredicateIterator& lhs,
                const Utf8SegmentByPredicateIterator& rhs) {
  if (lhs.is_end_ && rhs.is_end_) return true;
  if (lhs.is_end_ != rhs.is_end_) return false;
  return lhs.current_.first.data() == rhs.current_.first.data() &&
         lhs.current_.first.size() == rhs.current_.first.size() &&
         lhs.remaining_.data() == rhs.remaining_.data();
}

}  // namespace subako_nlp
