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

#include "subako_nlp/json/json_escape.h"

#include <string>

#include "absl/strings/ascii.h"
#include "absl/strings/string_view.h"

namespace subako_nlp {

std::string JsonEscape(absl::string_view s) {
  // Like `absl::Utf8SafeCHexEscape` but outputs valid JSON escapes per
  // RFC 7159 section 7 (no `\'`, and `\u00XX` instead of `\xXX`).
  std::string dest;
  for (char c : s) {
    switch (c) {
      case '\n':
        dest.append("\\n");
        break;
      case '\r':
        dest.append("\\r");
        break;
      case '\t':
        dest.append("\\t");
        break;
      case '\"':
        dest.append("\\\"");
        break;
      case '\\':
        dest.append("\\\\");
        break;
      default: {
        const unsigned char uc = static_cast<unsigned char>(c);
        if (uc < 0x80 && !absl::ascii_isprint(uc)) {
          dest.append("\\u00");
          constexpr absl::string_view kHexChars = "0123456789abcdef";
          dest.push_back(kHexChars[uc / 16]);
          dest.push_back(kHexChars[uc % 16]);
        } else {
          dest.push_back(c);
        }
        break;
      }
    }
  }
  return dest;
}

}  // namespace subako_nlp
