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

#include "subako_nlp/unicode/re2_tracked_rewrite.h"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>

#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "re2/re2.h"
#include "subako_nlp/unicode/icu_edits.h"
#include "subako_nlp/unicode/utf8_decode.h"
#include "unicode/edits.h"

namespace subako_nlp {
namespace {

constexpr int kMaxMatchedGroups = 2 + kMaxRewriteInContextCapturingGroups;

// Advances by one Unicode code point.
// Note: This is rare (used only for zero-width matches or rejected matches);
// normal rewrites jump over matched bytes in bulk.
bool NextCodePoint(const char* data_end, const char*& current_pos,
                   std::string& out, icu::Edits* edits) {
  if (current_pos >= data_end) {
    return false;
  }
  const size_t cp_len = std::min(FirstUtf8CodePointLen(current_pos),
                                 static_cast<size_t>(data_end - current_pos));
  out.append(current_pos, cp_len);
  if (edits != nullptr) {
    edits->addUnchanged(cp_len);
  }
  current_pos += cp_len;
  return true;
}

absl::Status CheckContextRegexp(absl::string_view context_name,
                                absl::string_view pattern) {
  if (pattern.empty()) return absl::OkStatus();
  RE2 test(pattern);
  if (!test.ok()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid ", context_name, " regexp: ", test.error()));
  }
  if (test.NumberOfCapturingGroups() > 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Capturing groups are not allowed in ", context_name, " regexp"));
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<std::unique_ptr<RE2>> CompileContextRegexp(
    absl::string_view left_context, absl::string_view match,
    absl::string_view right_context) {
  if (left_context.empty() && match.empty() && right_context.empty()) {
    return absl::InvalidArgumentError(
        "At least one of left_context, match, right_context must be nonempty");
  }

  ABSL_RETURN_IF_ERROR(CheckContextRegexp("left_context", left_context));
  ABSL_RETURN_IF_ERROR(CheckContextRegexp("right_context", right_context));
  if (absl::StartsWith(match, "?")) {
    return absl::InvalidArgumentError("match pattern cannot start with '?'");
  }
  {
    RE2 test(match);
    if (!test.ok()) {
      return absl::InvalidArgumentError(
          absl::StrCat("Invalid match regexp: ", test.error()));
    }
  }

  std::string combined_pattern;
  if (!left_context.empty()) {
    absl::StrAppend(&combined_pattern, "(?:", left_context, ")");
  }
  absl::StrAppend(&combined_pattern, "(", match, ")");
  if (!right_context.empty()) {
    absl::StrAppend(&combined_pattern, "(?:", right_context, ")");
  }

  auto matcher = std::make_unique<RE2>(combined_pattern);
  if (!matcher->ok()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Failed to compile combined regexp '", combined_pattern,
                     "': ", matcher->error()));
  }
  if (matcher->NumberOfCapturingGroups() < 1) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Compiled regexp has no capturing groups: '", combined_pattern, "'"));
  }

  return matcher;
}

absl::Status RewriteInContext(const RE2& regexp,
                              absl::FunctionRef<absl::StatusOr<bool>(
                                  absl::Span<const absl::string_view> matches,
                                  std::string& out, icu::Edits* edits)>
                                  replacer,
                              std::string& text, icu::Edits* edits) {
  if (!regexp.ok()) {
    return absl::InvalidArgumentError(
        "Invalid regexp passed to RewriteInContext");
  }

  const int num_capturing_groups = regexp.NumberOfCapturingGroups();
  if (num_capturing_groups < 1) {
    return absl::InvalidArgumentError(
        "Regexp passed to RewriteInContext must have at least one capturing "
        "group representing the match target");
  }
  const int num_match_refs =
      std::min(num_capturing_groups + 1, kMaxMatchedGroups);

  icu::Edits step_edits;
  icu::Edits* const step_edits_ptr = (edits != nullptr) ? &step_edits : nullptr;
  std::string out;
  out.reserve(text.size());

  const char* p = text.data();
  const char* const data_start = text.data();
  const char* const data_end = text.data() + text.size();
  const char* last_match_end = nullptr;
  int replacement_count = 0;
  absl::string_view matched_groups[kMaxMatchedGroups];

  while (p <= data_end) {
    const size_t current_byte = p - data_start;
    if (!regexp.Match(text, current_byte, text.size(), RE2::UNANCHORED,
                      matched_groups, num_match_refs)) {
      break;
    }

    if (p < matched_groups[0].data()) {
      const size_t nbytes_before_match = matched_groups[0].data() - p;
      out.append(p, nbytes_before_match);
      if (step_edits_ptr != nullptr) {
        step_edits.addUnchanged(nbytes_before_match);
      }
      p = matched_groups[0].data();
    }

    if (matched_groups[0].data() == last_match_end &&
        matched_groups[0].empty()) {
      if (!NextCodePoint(data_end, p, out, step_edits_ptr)) {
        break;
      }
      continue;
    }

    if (matched_groups[1].data() == nullptr) {
      matched_groups[1] = absl::string_view(matched_groups[0].data(), 0);
    }
    const absl::string_view to_replace = matched_groups[1];
    const size_t left_context_size =
        to_replace.data() - matched_groups[0].data();

    const size_t size_before_match = out.size();
    if (left_context_size > 0) {
      out.append(matched_groups[0].data(), left_context_size);
    }

    const size_t size_before_replacement = out.size();
    const absl::Span<const absl::string_view> user_matches(matched_groups + 1,
                                                           num_match_refs - 1);

    icu::Edits match_edits;
    icu::Edits* const match_edits_ptr =
        (step_edits_ptr != nullptr) ? &match_edits : nullptr;

    ABSL_ASSIGN_OR_RETURN(const bool replaced,
                          replacer(user_matches, out, match_edits_ptr));
    if (!replaced) {
      // Roll back the appended left context.
      out.resize(size_before_match);
      p = matched_groups[0].data();
      if (!NextCodePoint(data_end, p, out, step_edits_ptr)) {
        break;
      }
      continue;
    }

    if (left_context_size > 0 && step_edits_ptr != nullptr) {
      step_edits.addUnchanged(left_context_size);
    }

    const absl::string_view replaced_text(out.data() + size_before_replacement,
                                          out.size() - size_before_replacement);
    if (match_edits_ptr != nullptr) {
      if (match_edits.hasChanges()) {
        ++replacement_count;
      }
      ABSL_RETURN_IF_ERROR(AppendEdits(match_edits, step_edits));
    } else if (replaced_text != to_replace) {
      ++replacement_count;
    }

    const size_t match_bytes_consumed = left_context_size + to_replace.size();
    if (match_bytes_consumed > 0) {
      p = matched_groups[0].data() + match_bytes_consumed;
      last_match_end = p;
    } else {
      p = matched_groups[0].data();
      if (!NextCodePoint(data_end, p, out, step_edits_ptr)) {
        break;
      }
    }
  }

  if (replacement_count == 0) return absl::OkStatus();

  if (p < data_end) {
    const size_t trailing_bytes = data_end - p;
    out.append(p, trailing_bytes);
    if (edits != nullptr) step_edits.addUnchanged(trailing_bytes);
  }

  if (edits != nullptr) {
    ABSL_ASSIGN_OR_RETURN(*edits, ComposeEdits(*edits, step_edits));
  }
  text = std::move(out);
  return absl::OkStatus();
}

absl::Status AppendWithBackrefs(absl::string_view rewrite,
                                absl::Span<const absl::string_view> matches,
                                std::string& out, icu::Edits* edits) {
  if (edits != nullptr && rewrite == "\\1" && matches.size() >= 2 &&
      matches[1].data() != nullptr) {
    // A limited form of fine-grained edit tracking is supported for the
    // backreference "\\1" when it is a subspan of "\\0".
    //
    // This could be expanded to support other backreferences or even multiple
    // backreferences but so far we haven't needed anything more sophisticated.
    const size_t prefix_len = matches[1].data() - matches[0].data();
    const size_t suffix_len =
        matches[0].size() - prefix_len - matches[1].size();
    out.append(matches[1].data(), matches[1].size());
    edits->addReplace(prefix_len, 0);
    edits->addUnchanged(matches[1].size());
    edits->addReplace(suffix_len, 0);
    return absl::OkStatus();
  }

  if (edits != nullptr && rewrite == "\\0" && !matches.empty()) {
    out.append(matches[0].data(), matches[0].size());
    edits->addUnchanged(matches[0].size());
    return absl::OkStatus();
  }

  const size_t initial_out_size = out.size();
  for (const char *s = rewrite.data(), *end = s + rewrite.size(); s < end;
       ++s) {
    if (*s != '\\') {
      out.push_back(*s);
      continue;
    }
    ++s;
    if (s == end) {
      out.resize(initial_out_size);
      return absl::InvalidArgumentError(
          absl::StrCat("Rewrite pattern error: '\\' not allowed at end of '",
                       rewrite, "'."));
    }
    const char c = *s;
    if (c == '\\') {
      out.push_back('\\');
    } else if (absl::ascii_isdigit(c)) {
      const int n = c - '0';
      if (n >= matches.size()) {
        out.resize(initial_out_size);
        return absl::InvalidArgumentError(absl::StrCat(
            "Rewrite pattern '", rewrite, "' requests group \\", n,
            ", but matches span only contains ", matches.size(), " elements."));
      }
      const absl::string_view snip = matches[n];
      if (!snip.empty()) {
        out.append(snip.data(), snip.size());
      }
    } else {
      out.resize(initial_out_size);
      return absl::InvalidArgumentError(
          absl::StrCat("Rewrite pattern error in '", rewrite,
                       "': '\\' must be "
                       "followed by a digit or '\\'."));
    }
  }
  if (edits != nullptr && !matches.empty()) {
    const absl::string_view replaced_text(out.data() + initial_out_size,
                                          out.size() - initial_out_size);
    if (replaced_text == matches[0]) {
      edits->addUnchanged(matches[0].size());
    } else {
      edits->addReplace(matches[0].size(), replaced_text.size());
    }
  }
  return absl::OkStatus();
}

}  // namespace subako_nlp
