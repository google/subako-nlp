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

#include "subako_nlp/hamlex/entry_list_decoder.h"

#include <iterator>
#include <string>
#include <vector>

#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/hamlex/decoders/fixed_size_inline_string_decoder.h"
#include "subako_nlp/hamlex/decoders/single_byte_decoder.h"
#include "subako_nlp/hamlex/entry_decoder.h"
#include "subako_nlp/hamlex/field_decoder.h"
#include "subako_nlp/int_encoding/int_encode.h"

namespace subako_nlp::hamlex {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::VariantWith;

using TestFieldsDecoder =
    FieldsDecoder<FieldDecoder</*Id=*/0, SingleByteDecoder<char>>,
                  FieldDecoder</*Id=*/2, FixedSizeInlineStringDecoder>>;
using TestField = TestFieldsDecoder::value_type;
using TestEntryDecoder = EntryDecoder<TestFieldsDecoder>;

static_assert(
    std::input_iterator<EntryListDecoder<SingleByteDecoder<char>>::Iterator>);

TEST(EntryListDecoderTest, BasicTest) {
  std::string data;
  EncodeVarint32(&data, 0b101);
  data += 'x';
  data.append("ab");
  EncodeVarint32(&data, 0b100);
  data.append("cd");

  TestFieldsDecoder fields_decoder{SingleByteDecoder<char>{},
                                   FixedSizeInlineStringDecoder{2}};
  EntryListDecoder entry_list_decoder{/*id=*/10, &fields_decoder, data};

  EXPECT_EQ(entry_list_decoder.id(), 10);

  std::vector<EntryDecoder<TestFieldsDecoder>> entries(
      entry_list_decoder.begin(), entry_list_decoder.end());
  ASSERT_EQ(entries.size(), 2);
  std::vector<absl::StatusOr<TestField>> entry0(entries[0].begin(),
                                                entries[0].end());
  EXPECT_THAT(entry0, ElementsAre(IsOkAndHolds('x'), IsOkAndHolds("ab")));
  std::vector<absl::StatusOr<TestField>> entry1(entries[1].begin(),
                                                entries[1].end());
  EXPECT_THAT(entry1, ElementsAre(IsOkAndHolds("cd")));
}

TEST(EntryListDecoderTest, PostfixIncrementTest) {
  std::string data;
  EncodeVarint32(&data, 0b101);
  data += 'x';
  data.append("ab");
  EncodeVarint32(&data, 0b100);
  data.append("cd");

  TestFieldsDecoder fields_decoder{SingleByteDecoder<char>{},
                                   FixedSizeInlineStringDecoder{2}};
  EntryListDecoder entry_list_decoder{/*id=*/0, &fields_decoder, data};

  auto it = entry_list_decoder.begin();
  auto it_copy = it++;
  EXPECT_THAT(*it_copy->begin(), IsOkAndHolds(VariantWith<char>('x')));
  EXPECT_TRUE(it_copy->begin()->ok());  // tests `operator->()`
  EXPECT_THAT(*it->begin(),
              IsOkAndHolds(VariantWith<absl::string_view>(Eq("cd"))));
}

}  // namespace
}  // namespace subako_nlp::hamlex
