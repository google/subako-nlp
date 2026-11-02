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

#ifndef SUBAKO_NLP_UNICODE_TRUNCATE_STRING_H_
#define SUBAKO_NLP_UNICODE_TRUNCATE_STRING_H_

#include <string>

#include "absl/strings/string_view.h"

namespace subako_nlp {

// Truncates a UTF-8 string to a maximum number of Unicode code points,
// appending "…" if truncation occurs. The total number of code points in the
// returned string will not exceed max_code_points.
std::string TruncateStringWithEllipsis(absl::string_view input,
                                       int max_code_points);

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_UNICODE_TRUNCATE_STRING_H_
