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

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/textproto/testdata/textproto_print_test_message.pb.h"

namespace subako_nlp {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

TEST(ParseProtoTextFormatTest, ParsesValidMessageAndReturnsOk) {
  TestExample message;
  EXPECT_THAT(ParseProtoTextFormat("a: 1 b: 2", &message), IsOk());
  EXPECT_EQ(message.a(), 1);
  EXPECT_EQ(message.b(), 2);
}

TEST(ParseProtoTextFormatTest, ReturnsParserErrorsOnFailure) {
  TestExample message;
  EXPECT_THAT(ParseProtoTextFormat("gibberish", &message),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr(R"(no field named "gibberish".)")));
}

}  // namespace
}  // namespace subako_nlp
