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

#include "subako_nlp/textproto/textproto_print.h"

#include <memory>
#include <string>

#include "absl/log/check.h"
#include "absl/status/status_matchers.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "google/protobuf/descriptor.h"
#include "google/protobuf/text_format.h"
#include "gtest/gtest.h"
#include "subako_nlp/textproto/testdata/textproto_print_test_message.pb.h"
#include "subako_nlp/textproto/textproto_parse.h"

namespace subako_nlp {
namespace {

const google::protobuf::FieldDescriptor& SingleLineExampleField() {
  return *TestMessage::descriptor()->FindFieldByNumber(
      TestMessage::kSingleLineExampleFieldNumber);
}

class TextprotoPrintTest : public ::testing::Test {
 protected:
  void SetUp() override {
    printer_ = std::make_unique<google::protobuf::TextFormat::Printer>();
    RegisterSingleLineFieldValuePrinter(SingleLineExampleField(),
                                        printer_.get());
    RegisterSingleLineFieldValuePrinter(
        *TestMessage::descriptor()->FindFieldByNumber(
            TestMessage::kOptionalSingleLineExampleFieldNumber),
        printer_.get());

    CHECK_OK(ParseProtoTextFormat(R"pb(
                                    single_line_example { a: 1 b: 2 }
                                    single_line_example { a: 3 b: 4 }
                                    example { a: 10 b: 20 }
                                  )pb",
                                  &message_));
  }

  TestMessage message_;
  std::unique_ptr<google::protobuf::TextFormat::Printer> printer_;
};

TEST_F(TextprotoPrintTest, MultiLineMode) {
  printer_->SetSingleLineMode(false);
  std::string result;
  ASSERT_TRUE(printer_->PrintToString(message_, &result));
  EXPECT_EQ(result, R"(single_line_example { a: 1 b: 2 }
single_line_example { a: 3 b: 4 }
example {
  a: 10
  b: 20
}
)");
}

TEST_F(TextprotoPrintTest, SingleLineMode) {
  printer_->SetSingleLineMode(true);
  std::string result;
  ASSERT_TRUE(printer_->PrintToString(message_, &result));
  EXPECT_EQ(result,
            "single_line_example { a: 1 b: 2 } "
            "single_line_example { a: 3 b: 4 } "
            "example { a: 10 b: 20 } ");
}

TEST_F(TextprotoPrintTest, SingleLineUtf8TextProtoTest) {
  EXPECT_EQ(SingleLineUtf8TextProto(message_),
            "single_line_example { a: 1 b: 2 } "
            "single_line_example { a: 3 b: 4 } "
            "example { a: 10 b: 20 }");
}

TEST_F(TextprotoPrintTest, Utf8TextProtoTest) {
  constexpr char kExpected[] = R"(single_line_example {
  a: 1
  b: 2
}
single_line_example {
  a: 3
  b: 4
}
example {
  a: 10
  b: 20
}
)";
  EXPECT_EQ(kExpected, Utf8TextProto(message_));
}

TEST_F(TextprotoPrintTest, HandlesEmptyMessages) {
  EXPECT_EQ(SingleLineUtf8TextProto(TestMessage()), "");
}

TEST_F(TextprotoPrintTest, EmptySingleLineSubmessage) {
  auto message = TestMessage();
  message.mutable_optional_single_line_example();  // creates empty field
  std::string result;
  ASSERT_TRUE(printer_->PrintToString(message, &result));
  EXPECT_EQ(result, "optional_single_line_example {}\n");
}

TEST(TextprotoPrintRegistrationTest, ReturnsFalseOnFailure) {
  google::protobuf::TextFormat::Printer printer;
  EXPECT_TRUE(
      RegisterSingleLineFieldValuePrinter(SingleLineExampleField(), &printer));
  EXPECT_FALSE(
      RegisterSingleLineFieldValuePrinter(SingleLineExampleField(), &printer));
}

}  // namespace
}  // namespace subako_nlp
