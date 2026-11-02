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

#ifndef SUBAKO_NLP_TEXTPROTO_TEXTPROTO_PARSE_H_
#define SUBAKO_NLP_TEXTPROTO_TEXTPROTO_PARSE_H_

#include "absl/status/status.h"
#include "absl/strings/string_view.h"
#include "google/protobuf/message.h"

namespace subako_nlp {

// Parses the given input into the given message. If the parsing has failed,
// the status error message will contain detailed parse errors.
absl::Status ParseProtoTextFormat(absl::string_view input,
                                  google::protobuf::Message* message);

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_TEXTPROTO_TEXTPROTO_PARSE_H_
