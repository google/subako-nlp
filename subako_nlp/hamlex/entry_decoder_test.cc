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

#include "subako_nlp/hamlex/entry_decoder.h"

#include <string>
#include <vector>

#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/hamlex/decoders/fixed_size_inline_string_decoder.h"
#include "subako_nlp/hamlex/decoders/single_byte_decoder.h"
#include "subako_nlp/hamlex/field_decoder.h"
#include "subako_nlp/int_encoding/int_encode.h"

namespace subako_nlp::hamlex {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::IsEmpty;
using ::testing::VariantWith;

using TestFieldsDecoder =
    FieldsDecoder<FieldDecoder</*Id=*/0, SingleByteDecoder<char>>,
                  FieldDecoder</*Id=*/2, FixedSizeInlineStringDecoder>>;
using TestField = TestFieldsDecoder::value_type;
using TestEntryDecoder = EntryDecoder<TestFieldsDecoder>;

TEST(EntryDecoderTest, BasicTest) {
  std::string data;
  EncodeVarint32(&data, 0b101);
  data += 'x';
  data.append("ab");

  TestFieldsDecoder fields_decoder{SingleByteDecoder<char>{},
                                   FixedSizeInlineStringDecoder{2}};
  TestEntryDecoder entry_decoder{&fields_decoder, data};

  EXPECT_TRUE(entry_decoder.HasField(0));
  EXPECT_FALSE(entry_decoder.HasField(1));
  EXPECT_TRUE(entry_decoder.HasField(2));

  const std::vector<TestEntryDecoder::value_type> fields(entry_decoder.begin(),
                                                         entry_decoder.end());

  EXPECT_THAT(fields, ElementsAre(IsOkAndHolds(TestField{'x'}),
                                  IsOkAndHolds(TestField{"ab"})));
}

TEST(EntryDecoderTest, PostfixIncrementTest) {
  std::string data;
  EncodeVarint32(&data, 0b101);
  data += 'x';
  data.append("ab");

  TestFieldsDecoder fields_decoder{SingleByteDecoder<char>{},
                                   FixedSizeInlineStringDecoder{2}};
  TestEntryDecoder entry_decoder{&fields_decoder, data};

  auto it = entry_decoder.begin();
  auto it_copy = it++;
  EXPECT_THAT(*it_copy, IsOkAndHolds(VariantWith<char>('x')));
  EXPECT_TRUE(it_copy->ok());  // tests `operator->()`
  EXPECT_THAT(*it, IsOkAndHolds(VariantWith<absl::string_view>(Eq("ab"))));
}

TEST(EntryDecoderTest, EmptyTest) {
  std::string data;
  EncodeVarint32(&data, 0);

  TestFieldsDecoder fields_decoder{SingleByteDecoder<char>{},
                                   FixedSizeInlineStringDecoder{2}};
  TestEntryDecoder entry_decoder{&fields_decoder, data};

  const std::vector<TestEntryDecoder::value_type> fields(entry_decoder.begin(),
                                                         entry_decoder.end());
  EXPECT_THAT(fields, IsEmpty());
  EXPECT_TRUE(entry_decoder.data().empty());
}

TEST(EntryDecoderTest, SequentialEntriesConsumeMaskBeforePayload) {
  std::string data;
  EncodeVarint32(&data, 0b101);
  data += 'x';
  data.append("ab");
  EncodeVarint32(&data, 0b100);
  data.append("cd");

  TestFieldsDecoder fields_decoder{SingleByteDecoder<char>{},
                                   FixedSizeInlineStringDecoder{2}};

  TestEntryDecoder first{&fields_decoder, data};
  const std::vector<TestEntryDecoder::value_type> first_fields(first.begin(),
                                                               first.end());
  EXPECT_THAT(first_fields, ElementsAre(IsOkAndHolds(TestField{'x'}),
                                        IsOkAndHolds(TestField{"ab"})));

  TestEntryDecoder second{&fields_decoder, first.data()};
  const std::vector<TestEntryDecoder::value_type> second_fields(second.begin(),
                                                                second.end());
  EXPECT_THAT(second_fields, ElementsAre(IsOkAndHolds(TestField{"cd"})));
  EXPECT_TRUE(second.data().empty());
}

}  // namespace
}  // namespace subako_nlp::hamlex
