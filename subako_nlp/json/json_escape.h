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

#ifndef SUBAKO_NLP_JSON_JSON_ESCAPE_H_
#define SUBAKO_NLP_JSON_JSON_ESCAPE_H_

#include <string>

#include "absl/strings/string_view.h"

namespace subako_nlp {

// Escapes a UTF-8 string for inclusion inside a JSON string literal per
// RFC 7159 section 7.
std::string JsonEscape(absl::string_view s);

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_JSON_JSON_ESCAPE_H_
