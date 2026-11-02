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

#ifndef SUBAKO_NLP_TEXT_MATCHERS_TEXT_MATCHERS_H_
#define SUBAKO_NLP_TEXT_MATCHERS_TEXT_MATCHERS_H_

#include <cstddef>
#include <iosfwd>
#include <limits>
#include <ostream>
#include <tuple>
#include <type_traits>
#include <utility>

#include "absl/base/attributes.h"
#include "absl/strings/match.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/utility/utility.h"
#include "subako_nlp/unicode/unicode_string.h"

namespace subako_nlp::text_matchers {

// A parser combinator library for matching text.
// Matchers are cheap to construct and can be `constexpr`.
//
// Matchers can be matched left-to-right or right-left using
// the `MatchFrom`, `MatchAfter`, and `MatchBefore` functions.
//
// NOTE: All matches are greedy. Backtracking is not supported!
//
// Example:
//
//    int end = MatchFrom(
//      text_, pos,
//      Seq(Opt(Eq(' ')),
//          AnyOf("/", "|"),
//          Opt(Eq(' '))));

// Match beginning or end of sentence.
struct IsAnchor {};
std::ostream& operator<<(std::ostream& out, const IsAnchor& m);

// Match a string exactly.
struct EqString {
  absl::string_view value;
};
std::ostream& operator<<(std::ostream& out, const EqString& m);

// Match a single code point.
struct EqCodePoint {
  char32_t value;
};
std::ostream& operator<<(std::ostream& out, const EqCodePoint& m);

// Exact match.
constexpr EqString Eq(absl::string_view value) { return EqString{value}; }
constexpr EqCodePoint Eq(char32_t value) { return EqCodePoint{value}; }

namespace internal {

template <typename F>
using IsTextPosPredicate = std::enable_if_t<
    std::is_same_v<bool, decltype(std::declval<F>()(
                             std::declval<const UnicodeStringSlice>(), 0))>>;

template <typename F>
using IsChar32Predicate = std::enable_if_t<
    std::is_same_v<bool, decltype(std::declval<F>()(char32_t(0)))>>;

template <typename F>
using IsStringViewPredicate = std::enable_if_t<
    std::is_same_v<bool, decltype(std::declval<F>()(absl::string_view()))>>;

}  // namespace internal

// Match a single code point based on the given predicate(const UnicodeString&,
// int pos) value.
template <typename F, typename = internal::IsTextPosPredicate<F>>
struct CodePointIsT {
  F fn;
};
template <typename F, typename = internal::IsTextPosPredicate<F>>
constexpr CodePointIsT<F> CodePointIs(F&& fn) {
  return CodePointIsT<F>{std::forward<F>(fn)};
}

template <typename F>
inline std::ostream& operator<<(std::ostream& out, const CodePointIsT<F>& m) {
  return out << "CodePointIs(" << typeid(F).name() << ")";
}

// Match a single code point based on the given predicate(char32_t) value.
template <typename F, typename = internal::IsChar32Predicate<F>>
struct CodePointIsChar32T {
  F fn;
};
template <typename F, typename = internal::IsChar32Predicate<F>>
constexpr CodePointIsChar32T<F> CodePointIs(F&& fn) {
  return CodePointIsChar32T<F>{std::forward<F>(fn)};
}

template <typename F>
inline std::ostream& operator<<(std::ostream& out,
                                const CodePointIsChar32T<F>& m) {
  return out << "CodePointIs(" << typeid(F).name() << ")";
}

// Match a single code point based on the given predicate(string_view) value.
template <typename F, typename = internal::IsStringViewPredicate<F>>
struct CodePointIsUTF8T {
  F fn;
};
template <typename F, typename = internal::IsStringViewPredicate<F>>
constexpr CodePointIsUTF8T<F> CodePointIs(F&& fn) {
  return CodePointIsUTF8T<F>{std::forward<F>(fn)};
}

template <typename F>
inline std::ostream& operator<<(std::ostream& out,
                                const CodePointIsUTF8T<F>& m) {
  return out << "CodePointIs(" << typeid(F).name() << ")";
}

// Match without advancing the position, aka lookahead.
template <typename Matcher>
struct PeekT {
  Matcher matcher;
};
template <typename Matcher>
constexpr PeekT<Matcher> Peek(Matcher matcher) {
  return PeekT<Matcher>{matcher};
}

template <typename Matcher>
std::ostream& operator<<(std::ostream& out, const PeekT<Matcher>& m) {
  return out << "Peek(" << m.matcher << ")";
}

// Negate match.
// NOTE: Not('a') matches an empty string (unlike [^a] in regular expressions).
template <typename Matcher>
struct NotT {
  Matcher matcher;
};
template <typename Matcher>
constexpr NotT<Matcher> Not(Matcher matcher) {
  return NotT<Matcher>{matcher};
}

template <typename Matcher>
std::ostream& operator<<(std::ostream& out, const NotT<Matcher>& m) {
  return out << "Not(" << m.matcher << ")";
}

// Optional match.
template <typename Matcher>
struct OptT {
  Matcher matcher;
};

template <typename Matcher>
constexpr OptT<Matcher> Opt(Matcher matcher) {
  return OptT<Matcher>{matcher};
}

template <typename Matcher>
constexpr std::ostream& operator<<(std::ostream& out, const OptT<Matcher>& m) {
  return out << "Opt(" << m.matcher << ")";
}

// Star match: Zero or more.
template <typename Matcher>
struct StarT {
  Matcher matcher;
};

template <typename Matcher>
constexpr StarT<Matcher> Star(Matcher matcher) {
  return StarT<Matcher>{matcher};
}

template <typename Matcher>
constexpr std::ostream& operator<<(std::ostream& out, const StarT<Matcher>& m) {
  return out << "Star(" << m.matcher << ")";
}

// Plus match: One or more.
template <typename Matcher>
struct PlusT {
  Matcher matcher;
};

template <typename Matcher>
constexpr PlusT<Matcher> Plus(Matcher matcher) {
  return PlusT<Matcher>{matcher};
}

template <typename Matcher>
constexpr std::ostream& operator<<(std::ostream& out, const PlusT<Matcher>& m) {
  return out << "Plus(" << m.matcher << ")";
}

template <typename Matcher>
struct RepeatT {
  std::size_t min;
  std::size_t max;

  static constexpr std::size_t kNoMax = std::numeric_limits<std::size_t>::max();

  bool has_max() const { return max != kNoMax; }

  Matcher matcher;
};

// Repeat between `min` and `max` times (inclusive).
template <typename Matcher>
constexpr RepeatT<Matcher> Repeat(std::size_t min, std::size_t max,
                                  Matcher matcher) {
  return RepeatT<Matcher>{min, max, matcher};
}

// Repeat exactly `n` times.
template <typename Matcher>
constexpr RepeatT<Matcher> RepeatN(std::size_t n, Matcher matcher) {
  return RepeatT<Matcher>{n, n, matcher};
}

// Repeat at least `n` times.
template <typename Matcher>
constexpr RepeatT<Matcher> AtLeast(std::size_t n, Matcher matcher) {
  return RepeatT<Matcher>{n, RepeatT<Matcher>::kNoMax, matcher};
}

template <typename Matcher>
constexpr std::ostream& operator<<(std::ostream& out,
                                   const RepeatT<Matcher>& m) {
  if (m.has_max()) {
    if (m.min == m.max) {
      return out << "RepeatN(" << m.max << m.matcher << ")";
    } else {
      return out << "Repeat(" << m.min << m.max << m.matcher << ")";
    }
  } else {
    return out << "AtLeast(" << m.min << m.matcher << ")";
  }
}

// Matches a sequence.
template <typename... Matchers>
struct SeqT {
  std::tuple<Matchers...> matchers;
};

template <typename... Matchers>
constexpr SeqT<Matchers...> Seq(Matchers... matchers) {
  return SeqT<Matchers...>{{matchers...}};
}

template <typename... Matchers>
std::ostream& operator<<(std::ostream& out, const SeqT<Matchers...>& m) {
  return out << "Seq("
             << absl::StrJoin(m.matchers, ", ", absl::StreamFormatter()) << ")";
}

// Succeeds if any of the given matchers succeed.
template <typename... Matchers>
struct AnyOfT {
  std::tuple<Matchers...> matchers;
};

template <typename... Matchers>
constexpr AnyOfT<Matchers...> AnyOf(Matchers... matchers) {
  return AnyOfT<Matchers...>{{matchers...}};
}

template <typename... Matchers>
std::ostream& operator<<(std::ostream& out, const AnyOfT<Matchers...>& m) {
  return out << "AnyOf("
             << absl::StrJoin(m.matchers, ", ", absl::StreamFormatter()) << ")";
}

// Succeeds if all of the given matchers succeed. Longest-width.
template <typename... Matchers>
struct AllOfT {
  std::tuple<Matchers...> matchers;
};

template <typename... Matchers>
constexpr AllOfT<Matchers...> AllOf(Matchers... matchers) {
  return AllOfT<Matchers...>{{matchers...}};
}

template <typename... Matchers>
std::ostream& operator<<(std::ostream& out, const AllOfT<Matchers...>& m) {
  return out << "AllOf("
             << absl::StrJoin(m.matchers, ", ", absl::StreamFormatter()) << ")";
}

namespace internal {

// Internal representation of match index:
// Negative integer: No match up to `-pos - 1` (e.g -2 means no match at 1).
// Positive integer: Match at `pos`.
inline int NegateMatch(int pos) { return -pos - 1; }
inline int Ret(bool found, int pos) { return found ? pos : NegateMatch(pos); }

template <typename Evaluator>
class BaseEvaluator {
 public:
  BaseEvaluator(const UnicodeStringSlice& text, int pos)
      : text_(text), pos_(pos) {}

  template <typename Matcher>
  int operator()(const OptT<Matcher>& m) const {
    const int match = visit(m.matcher);
    return match >= 0 ? match : pos_;
  }

  template <typename Matcher>
  int operator()(const StarT<Matcher>& m) const {
    int prev_match = pos_;
    int match;
    while ((match = visit(m.matcher, prev_match)) >= 0) {
      prev_match = match;
    }
    return prev_match;
  }

  template <typename Matcher>
  int operator()(const PlusT<Matcher>& m) const {
    int prev_match = pos_;
    int match;
    while ((match = visit(m.matcher, prev_match)) >= 0) {
      prev_match = match;
    }
    return prev_match == pos_ ? match : prev_match;
  }

  template <typename Matcher>
  int operator()(const RepeatT<Matcher>& m) const {
    int prev_match = pos_;
    int match;

    std::size_t num_matches = 0;
    while ((match = visit(m.matcher, prev_match)) >= 0) {
      prev_match = match;
      ++num_matches;
      if (m.has_max() && num_matches == m.max) break;
    }
    return num_matches >= m.min ? prev_match : match;
  }

  template <typename Matcher>
  int operator()(const PeekT<Matcher>& m) const {
    return visit(m.matcher) >= 0 ? pos_ : NegateMatch(pos_);
  }

  template <typename Matcher>
  int operator()(const NotT<Matcher>& m) const {
    return NegateMatch(visit(m.matcher));
  }

 protected:
  template <typename Matcher>
  int visit(const Matcher& matcher) const {
    return (*static_cast<const Evaluator*>(this))(matcher);
  }

  template <typename Matcher>
  int visit(const Matcher& matcher, int new_pos) const {
    return Evaluator(text_, new_pos)(matcher);
  }

  const UnicodeStringSlice& text_;
  const int pos_;
};

// Matches to the right, including the position itself.
class InclusiveRightEvaluator : public BaseEvaluator<InclusiveRightEvaluator> {
 public:
  InclusiveRightEvaluator(const UnicodeStringSlice& text, int pos)
      : BaseEvaluator<InclusiveRightEvaluator>::BaseEvaluator(text, pos),
        len_(text.size()) {}

  using BaseEvaluator<InclusiveRightEvaluator>::operator();

  int operator()(const IsAnchor&) const { return Ret(pos_ == len_, pos_); }

  template <typename F>
  int operator()(const CodePointIsT<F>& predicate) const {
    if (pos_ == len_) return NegateMatch(pos_);
    return Ret(predicate.fn(text_, pos_), pos_ + 1);
  }

  template <typename F>
  int operator()(const CodePointIsChar32T<F>& predicate) const {
    if (pos_ == len_) return NegateMatch(pos_);
    return Ret(predicate.fn(text_.code_point(pos_)), pos_ + 1);
  }

  template <typename F>
  int operator()(const CodePointIsUTF8T<F>& predicate) const {
    if (pos_ == len_) return NegateMatch(pos_);
    return Ret(predicate.fn(text_.utf8_code_point(pos_)), pos_ + 1);
  }

  int operator()(const EqString& m) const {
    const absl::string_view suffix = text_.utf8_slice(pos_, len_);
    if (suffix.size() < m.value.size()) return NegateMatch(len_);
    return Ret(absl::StartsWith(suffix, m.value),
               text_.utf8_to_code_point_index(suffix.data() + m.value.size() -
                                              text_.str().data()));
  }

  int operator()(const EqCodePoint& m) const {
    if (pos_ == len_) return NegateMatch(len_);
    return Ret(text_.code_point(pos_) == m.value, pos_ + 1);
  }

  template <typename... Matchers>
  int operator()(const SeqT<Matchers...>& seq) const {
    return seq_expand(pos_, seq.matchers,
                      absl::make_index_sequence<sizeof...(Matchers)>());
  }

  template <typename... Matchers>
  int operator()(const AnyOfT<Matchers...>& any_of) const {
    return any_of_expand(NegateMatch(pos_), any_of.matchers,
                         absl::make_index_sequence<sizeof...(Matchers)>());
  }

  template <typename... Matchers>
  int operator()(const AllOfT<Matchers...>& all_of) const {
    return all_of_expand(pos_, all_of.matchers,
                         absl::make_index_sequence<sizeof...(Matchers)>());
  }

 private:
  template <typename... Matchers, std::size_t... Indices>
  int any_of_expand(int longest_fail, const std::tuple<Matchers...>& ts,
                    absl::index_sequence<Indices...>) const {
    return any_of_iter(longest_fail, std::get<Indices>(ts)...);
  }

  template <typename Matcher, typename... Rest>
  int any_of_iter(int longest_fail, const Matcher& matcher,
                  Rest... rest) const {
    const int matched = visit(matcher);
    if (matched >= 0) return matched;
    if (matched < longest_fail) longest_fail = matched;
    return any_of_iter(longest_fail, rest...);
  }
  int any_of_iter(int longest_fail) const { return longest_fail; }

  template <typename... Matchers, std::size_t... Indices>
  int all_of_expand(int longest_ok, const std::tuple<Matchers...>& ts,
                    absl::index_sequence<Indices...>) const {
    return all_of_iter(longest_ok, std::get<Indices>(ts)...);
  }

  template <typename Matcher, typename... Rest>
  int all_of_iter(int longest_ok, const Matcher& matcher, Rest... rest) const {
    const int matched = visit(matcher);
    if (matched < 0) return matched;
    if (matched > longest_ok) longest_ok = matched;
    return all_of_iter(longest_ok, rest...);
  }
  int all_of_iter(int longest_ok) const { return longest_ok; }

  template <typename... Matchers, std::size_t... Indices>
  int seq_expand(int cur_pos, const std::tuple<Matchers...>& ts,
                 absl::index_sequence<Indices...>) const {
    return seq_iter(cur_pos, std::get<Indices>(ts)...);
  }

  template <typename... Matchers>
  int seq_iter(int cur_pos, Matchers&&... matchers) const {
    [[maybe_unused]] const bool matched =
        (((cur_pos = visit(matchers, cur_pos)) >= 0) && ...);
    return cur_pos;
  }

  const int len_;
};

template <std::size_t... Indices>
constexpr decltype(absl::index_sequence<sizeof...(Indices) - 1U - Indices...>{})
    reverse_index_sequence(absl::index_sequence<Indices...> const&) {
  return {};
}

template <std::size_t N>
using make_reverse_index_sequence =
    decltype(reverse_index_sequence(absl::make_index_sequence<N>{}));

// Matches to the left, excluding the position itself.
class ExclusiveLeftEvaluator : public BaseEvaluator<ExclusiveLeftEvaluator> {
 public:
  using BaseEvaluator<ExclusiveLeftEvaluator>::BaseEvaluator;
  using BaseEvaluator<ExclusiveLeftEvaluator>::operator();

  int operator()(const IsAnchor&) const { return Ret(pos_ == 0, pos_); }

  template <typename F>
  int operator()(const CodePointIsT<F>& predicate) const {
    if (pos_ == 0) return NegateMatch(0);
    return Ret(predicate.fn(text_, pos_ - 1), pos_ - 1);
  }

  template <typename F>
  int operator()(const CodePointIsChar32T<F>& predicate) const {
    if (pos_ == 0) return NegateMatch(0);
    return Ret(predicate.fn(text_.code_point(pos_ - 1)), pos_ - 1);
  }

  template <typename F>
  int operator()(const CodePointIsUTF8T<F>& predicate) const {
    if (pos_ == 0) return NegateMatch(0);
    return Ret(predicate.fn(text_.utf8_code_point(pos_ - 1)), pos_ - 1);
  }

  int operator()(const EqString& m) const {
    const absl::string_view prefix = text_.utf8_slice(0, pos_);
    if (prefix.size() < m.value.size()) return NegateMatch(0);
    return Ret(absl::EndsWith(prefix, m.value),
               text_.utf8_to_code_point_index(prefix.size() - m.value.size()));
  }

  int operator()(const EqCodePoint& m) const {
    if (pos_ == 0) return NegateMatch(0);
    return Ret(text_.code_point(pos_ - 1) == m.value, pos_ - 1);
  }

  template <typename... Matchers>
  int operator()(const SeqT<Matchers...>& seq) const {
    return seq_expand(pos_, seq.matchers,
                      make_reverse_index_sequence<sizeof...(Matchers)>());
  }

  template <typename... Matchers>
  int operator()(const AnyOfT<Matchers...>& any_of) const {
    return any_of_expand(NegateMatch(pos_), any_of.matchers,
                         absl::make_index_sequence<sizeof...(Matchers)>());
  }

  template <typename... Matchers>
  int operator()(const AllOfT<Matchers...>& all_of) const {
    return all_of_expand(pos_, all_of.matchers,
                         absl::make_index_sequence<sizeof...(Matchers)>());
  }

 private:
  template <typename... Matchers, std::size_t... Indices>
  int any_of_expand(int longest_fail, const std::tuple<Matchers...>& ts,
                    absl::index_sequence<Indices...>) const {
    return any_of_iter(longest_fail, std::get<Indices>(ts)...);
  }

  template <typename Matcher, typename... Rest>
  int any_of_iter(int longest_fail, const Matcher& matcher,
                  Rest... rest) const {
    const int matched = visit(matcher);
    if (matched >= 0) return matched;
    if (matched > longest_fail) longest_fail = matched;
    return any_of_iter(longest_fail, rest...);
  }
  int any_of_iter(int longest_fail) const { return longest_fail; }

  template <typename... Matchers, std::size_t... Indices>
  int all_of_expand(int longest_ok, const std::tuple<Matchers...>& ts,
                    absl::index_sequence<Indices...>) const {
    return all_of_iter(longest_ok, std::get<Indices>(ts)...);
  }

  template <typename Matcher, typename... Rest>
  int all_of_iter(int longest_ok, const Matcher& matcher, Rest... rest) const {
    const int matched = visit(matcher);
    if (matched < 0) return matched;
    if (matched < longest_ok) longest_ok = matched;
    return all_of_iter(longest_ok, rest...);
  }
  int all_of_iter(int longest_ok) const { return longest_ok; }

  template <typename... Matchers, std::size_t... Indices>
  int seq_expand(int cur_pos, const std::tuple<Matchers...>& ts,
                 absl::index_sequence<Indices...>) const {
    return seq_iter(cur_pos, std::get<Indices>(ts)...);
  }

  template <typename... Matchers>
  int seq_iter(int cur_pos, Matchers&&... matchers) const {
    [[maybe_unused]] const bool matched =
        (((cur_pos = visit(matchers, cur_pos)) >= 0) && ...);
    return cur_pos;
  }
};

}  // namespace internal

// The result of a match.
struct MatchResult {
  bool ok() const { return pos >= 0; }

  // Returns the first position that wasn't checked when matching.
  int next_pos() const { return pos >= 0 ? pos : internal::NegateMatch(pos); }

  // Non-negative only if the match was successful.
  int pos = -1;

  ABSL_MUST_USE_RESULT
  MatchResult negate() const { return {internal::NegateMatch(pos)}; }
};

// Matches context to the left of `pos` (excluding `pos` itself).
// `pos` is a Unicode code point index.
//
// MatchResult `pos` is the start index of the match.
template <typename Matcher>
MatchResult MatchBefore(const UnicodeStringSlice& text, int pos,
                        const Matcher& m) {
  return MatchResult{internal::ExclusiveLeftEvaluator(text, pos)(m)};
}
template <typename Matcher>
MatchResult MatchBefore(const UnicodeString& text, int pos, const Matcher& m) {
  return MatchBefore(UnicodeStringSlice{text}, pos, m);
}
template <typename Matcher>
bool EndMatches(const UnicodeStringSlice& text, const Matcher& m) {
  return MatchBefore(text, text.size(), m).ok();
}
template <typename Matcher>
bool EndMatches(const UnicodeString& text, const Matcher& m) {
  return EndMatches(UnicodeStringSlice{text}, m).ok();
}

// Matches the sentence from the given position, inclusive.
//
// MatchResult `pos` is the exclusive end index of the match.
template <typename Matcher>
MatchResult MatchFrom(const UnicodeStringSlice& text, int pos,
                      const Matcher& m) {
  return MatchResult{internal::InclusiveRightEvaluator(text, pos)(m)};
}
template <typename Matcher>
MatchResult MatchFrom(const UnicodeString& text, int pos, const Matcher& m) {
  return MatchFrom(UnicodeStringSlice{text}, pos, m);
}
template <typename Matcher>
bool Matches(const UnicodeStringSlice& text, int pos, const Matcher& m) {
  return MatchFrom(text, pos, m).ok();
}
template <typename Matcher>
bool Matches(const UnicodeString& text, int pos, const Matcher& m) {
  return Matches(UnicodeStringSlice{text}, pos, m);
}
template <typename Matcher>
bool Matches(const UnicodeStringSlice& text, const Matcher& m) {
  return MatchFrom(text, 0, m).ok();
}
template <typename Matcher>
bool Matches(const UnicodeString& text, const Matcher& m) {
  return Matches(UnicodeStringSlice{text}, m);
}

// Matches context to the right of `pos` (excluding `pos` itself).
// `pos` is a Unicode code point index.
//
// MatchResult `pos` is the inclusive end index of the match.
template <typename Matcher>
MatchResult MatchAfter(const UnicodeStringSlice& text, int pos,
                       const Matcher& m) {
  auto result = MatchFrom(text, pos + 1, m);
  result.pos -= 1;
  return result;
}
template <typename Matcher>
MatchResult MatchAfter(const UnicodeString& text, int pos, const Matcher& m) {
  return MatchAfter(UnicodeStringSlice{text}, pos, m);
}

}  // namespace subako_nlp::text_matchers

#endif  // SUBAKO_NLP_TEXT_MATCHERS_TEXT_MATCHERS_H_
