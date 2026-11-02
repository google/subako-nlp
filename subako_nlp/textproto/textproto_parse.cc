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

#include "subako_nlp/textproto/textproto_parse.h"

#include <string>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "google/protobuf/io/tokenizer.h"
#include "google/protobuf/message.h"
#include "google/protobuf/text_format.h"

namespace subako_nlp {
namespace {

class StringErrorCollector : public google::protobuf::io::ErrorCollector {
 public:
  explicit StringErrorCollector(std::string* error_text)
      : error_text_(error_text) {}

  StringErrorCollector(const StringErrorCollector&) = delete;
  StringErrorCollector& operator=(const StringErrorCollector&) = delete;

  void RecordError(int line, int column, absl::string_view message) override {
    absl::SubstituteAndAppend(error_text_, "$0($1): $2\n", line, column,
                              message);
  }

  void RecordWarning(int line, int column, absl::string_view message) override {
    RecordError(line, column, message);
  }

 private:
  std::string* const error_text_;
};

}  // namespace

absl::Status ParseProtoTextFormat(absl::string_view input,
                                  google::protobuf::Message* message) {
  std::string errors;
  StringErrorCollector error_collector(&errors);
  google::protobuf::TextFormat::Parser parser;
  parser.RecordErrorsTo(&error_collector);

  if (!parser.ParseFromString(input, message)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Error parsing ", message->GetTypeName(), ": ", errors));
  }
  return absl::OkStatus();
}

}  // namespace subako_nlp
