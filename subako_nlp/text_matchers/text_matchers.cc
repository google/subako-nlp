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

#include "subako_nlp/text_matchers/text_matchers.h"

#include <ostream>

#include "absl/strings/escaping.h"
#include "absl/strings/str_cat.h"

namespace subako_nlp::text_matchers {

std::ostream& operator<<(std::ostream& out, const IsAnchor& m) {
  return out << "IsAnchor()";
}

std::ostream& operator<<(std::ostream& out, const EqString& m) {
  return out << "Eq(\"" << absl::Utf8SafeCHexEscape(m.value) << "\")";
}

std::ostream& operator<<(std::ostream& out, const EqCodePoint& m) {
  return out << "Eq(U'\\x" << absl::StrCat(absl::Hex(m.value)) << "')";
}

}  // namespace subako_nlp::text_matchers
