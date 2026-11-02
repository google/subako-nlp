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

#ifndef SUBAKO_NLP_UNICODE_UTF8_NORMALIZE_H_
#define SUBAKO_NLP_UNICODE_UTF8_NORMALIZE_H_

#include <string>

#include "absl/base/nullability.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/strings/string_view.h"
#include "unicode/edits.h"

namespace subako_nlp {

// Determines whether an input UTF-8 string is in Unicode Normal Form C.
absl::StatusOr<bool> Utf8IsNFCNormalized(absl::string_view input);

// Normalizes an input UTF-8 string to Unicode Normal Form C.
absl::Status Utf8NormalizeToNFC(std::string* input);

// Normalizes an input UTF-8 string to Unicode Normal Form D.
// Characters are decomposed by canonical equivalence.
absl::Status Utf8NormalizeToNFD(std::string* input);

// Normalizes an input UTF-8 string to Unicode Normal Form C, providing the
// alignments between the input and the output. In Chrome all normalization is
// done in JavaScript and thus this function is not supported.
// Characters are decomposed and then re-composed by canonical equivalence.
absl::Status Utf8NormalizeToNFC(absl::string_view input, std::string* output,
                                icu::Edits* absl_nullable edits = nullptr);

// Normalizes an input UTF-8 string to Unicode Normal Form KC.
// If edits is given, sets it to reflect mapping from input to output.
absl::Status Utf8NormalizeToNFKC(absl::string_view input, std::string* output,
                                 icu::Edits* absl_nullable edits = nullptr);

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_UNICODE_UTF8_NORMALIZE_H_
