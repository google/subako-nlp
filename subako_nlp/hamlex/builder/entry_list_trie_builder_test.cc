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

#include "subako_nlp/hamlex/builder/entry_list_trie_builder.h"

#include <utility>

#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/hamlex/builder/encoders/fixed_size_inline_string_encoder.h"
#include "subako_nlp/hamlex/builder/encoders/single_byte_encoder.h"
#include "subako_nlp/hamlex/builder/field_encoder.h"
#include "subako_nlp/hamlex/builder/trie_builder.h"
#include "subako_nlp/hamlex/decoders/fixed_size_inline_string_decoder.h"
#include "subako_nlp/hamlex/decoders/single_byte_decoder.h"
#include "subako_nlp/hamlex/entry_list_trie.h"
#include "subako_nlp/hamlex/field_decoder.h"

namespace subako_nlp::hamlex {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::Eq;
using ::testing::Field;
using ::testing::VariantWith;

struct OtherChar {
  char value;
};

using OtherCharEncoder = EncoderTypeAlias<SingleByteEncoder<char>, OtherChar>;
using OtherCharDecoder = DecoderTypeAlias<SingleByteDecoder<char>, OtherChar>;

using TestFieldsEncoder =
    FieldsEncoder<FieldEncoder</*Id=*/0, SingleByteEncoder<char>>,
                  FieldEncoder</*Id=*/2, FixedSizeInlineStringEncoder>,
                  FieldEncoder</*Id=*/3, OtherCharEncoder>>;

using TestFieldsDecoder =
    FieldsDecoder<FieldDecoder</*Id=*/0, SingleByteDecoder<char>>,
                  FieldDecoder</*Id=*/2, FixedSizeInlineStringDecoder>,
                  FieldDecoder</*Id=*/3, OtherCharDecoder>>;

TEST(EntryListTrieBuilderTest, Basic) {
  TrieBuilder trie_builder;
  trie_builder.Add("first");
  trie_builder.Add("second");
  trie_builder.Add("third");
  const TrieBuilderResult trie_builder_result = std::move(trie_builder).Build();

  EntryListTrieBuilder builder{
      &trie_builder_result,
      TestFieldsEncoder{SingleByteEncoder<char>{},
                        FixedSizeInlineStringEncoder{2}, OtherCharEncoder{}}};
  {
    auto entries = builder.Add();
    {
      auto entry = entries.AddEntry();
      ABSL_ASSERT_OK(entry.Encode("a0"));
      ABSL_ASSERT_OK(entry.Encode(OtherChar{'A'}));
      ABSL_ASSERT_OK(entry.Encode('a'));
    }
    {
      auto entry = entries.AddEntry();
      ABSL_ASSERT_OK(entry.Encode('b'));
    }
  }
  {
    auto entries = builder.Add();
    {
      auto entry = entries.AddEntry();
      ABSL_ASSERT_OK(entry.Encode('x'));
    }
    {
      auto entry = entries.AddEntry();
      ABSL_ASSERT_OK(entry.Encode('y'));
    }
  }
  {
    auto entries = builder.Add();
    {
      auto entry = entries.AddEntry();
      ABSL_ASSERT_OK(entry.Encode('x'));
    }
    {
      auto entry = entries.AddEntry();
      ABSL_ASSERT_OK(entry.Encode('y'));
    }
  }

  const EntryListTrieBuilderResult result = std::move(builder).Build();

  ABSL_ASSERT_OK_AND_ASSIGN(
      auto trie, EntryListTrie<TestFieldsDecoder>::From(
                     result.trie().data(),
                     TestFieldsDecoder{SingleByteDecoder<char>{},
                                       FixedSizeInlineStringDecoder{2},
                                       OtherCharDecoder{}},
                     result.entry_list_data(), result.entry_list_offsets()));

  auto trie_it = trie.begin();
  EXPECT_EQ((*trie_it).key, "first");
  {
    auto entry_it = (*trie_it).value.begin();
    {
      auto fields_it = entry_it->begin();
      EXPECT_THAT(*fields_it++, IsOkAndHolds(VariantWith<char>('a')));
      EXPECT_THAT(*fields_it++,
                  IsOkAndHolds(VariantWith<absl::string_view>(Eq("a0"))));
      EXPECT_THAT(*fields_it++, IsOkAndHolds(VariantWith<OtherChar>(
                                    Field(&OtherChar::value, Eq('A')))));
      EXPECT_EQ(fields_it, entry_it->end());
    }
    ++entry_it;
    {
      auto fields_it = entry_it->begin();
      EXPECT_THAT(*fields_it++, IsOkAndHolds(VariantWith<char>('b')));
      EXPECT_EQ(fields_it, entry_it->end());
    }
    ++entry_it;
    EXPECT_EQ(entry_it, (*trie_it).value.end());
  }

  ++trie_it;
  EXPECT_EQ((*trie_it).key, "second");
  {
    auto entry_it = (*trie_it).value.begin();
    {
      auto fields_it = entry_it->begin();
      EXPECT_THAT(*fields_it++, IsOkAndHolds(VariantWith<char>('x')));
      EXPECT_EQ(fields_it, entry_it->end());
    }
    ++entry_it;
    {
      auto fields_it = entry_it->begin();
      EXPECT_THAT(*fields_it++, IsOkAndHolds(VariantWith<char>('y')));
      EXPECT_EQ(fields_it, entry_it->end());
    }
    ++entry_it;
    EXPECT_EQ(entry_it, (*trie_it).value.end());
  }
  ++trie_it;
  EXPECT_EQ((*trie_it).key, "third");
  {
    auto entry_it = (*trie_it).value.begin();
    // The entry list of "third" is the same as that of "second".
    // We expect this to be encoded as a reference.
    {
      auto fields_it = entry_it->begin();
      EXPECT_THAT(*fields_it++, IsOkAndHolds(VariantWith<char>('x')));
      EXPECT_EQ(fields_it, entry_it->end());
    }
    ++entry_it;
    {
      auto fields_it = entry_it->begin();
      EXPECT_THAT(*fields_it++, IsOkAndHolds(VariantWith<char>('y')));
      EXPECT_EQ(fields_it, entry_it->end());
    }
    ++entry_it;
    EXPECT_EQ(entry_it, (*trie_it).value.end());
  }
  ++trie_it;
  EXPECT_EQ(trie_it, trie.end());
}

TEST(EntryListTrieBuilderTest, ToFlatBuffer) {
  using TestFieldsEncoder =
      FieldsEncoder<FieldEncoder</*Id=*/0, SingleByteEncoder<char>>>;
  using TestFieldsDecoder =
      FieldsDecoder<FieldDecoder</*Id=*/0, SingleByteDecoder<char>>>;

  TrieBuilder trie_builder;
  trie_builder.Add("first");
  const TrieBuilderResult trie_builder_result = std::move(trie_builder).Build();

  EntryListTrieBuilder builder{&trie_builder_result,
                               TestFieldsEncoder{SingleByteEncoder<char>{}}};
  {
    auto entries = builder.Add();
    {
      auto entry = entries.AddEntry();
      ABSL_ASSERT_OK(entry.Encode('a'));
    }
  }

  const EntryListTrieBuilderResult result = std::move(builder).Build();
  flatbuffers::FlatBufferBuilder fbb;

  ABSL_ASSERT_OK_AND_ASSIGN(
      auto trie,
      EntryListTrie<TestFieldsDecoder>::From(
          *flatbuffers::GetTemporaryPointer(fbb, result.ToFlatBuffer(fbb)),
          TestFieldsDecoder{SingleByteDecoder<char>{}}));

  auto trie_it = trie.begin();
  EXPECT_EQ((*trie_it).key, "first");
  {
    auto entry_it = (*trie_it).value.begin();
    {
      auto fields_it = entry_it->begin();
      EXPECT_THAT(*fields_it++, IsOkAndHolds(VariantWith<char>('a')));
      EXPECT_EQ(fields_it, entry_it->end());
    }
    ++entry_it;
    EXPECT_EQ(entry_it, (*trie_it).value.end());
  }
  ++trie_it;
  EXPECT_EQ(trie_it, trie.end());
}

TEST(EntryListTrieBuilderTest, EmptyEntryList) {
  using TestFieldsEncoder =
      FieldsEncoder<FieldEncoder</*Id=*/0, SingleByteEncoder<char>>>;
  using TestFieldsDecoder =
      FieldsDecoder<FieldDecoder</*Id=*/0, SingleByteDecoder<char>>>;

  TrieBuilder trie_builder;
  trie_builder.Add("first");
  trie_builder.Add("second");
  const TrieBuilderResult trie_builder_result = std::move(trie_builder).Build();

  EntryListTrieBuilder builder{&trie_builder_result,
                               TestFieldsEncoder{SingleByteEncoder<char>{}}};
  {
    auto entries = builder.Add();
    {
      auto entry = entries.AddEntry();
    }
  }
  {
    auto entries = builder.Add();
    {
      auto entry = entries.AddEntry();
    }
    {
      auto entry = entries.AddEntry();
    }
  }
  const EntryListTrieBuilderResult result = std::move(builder).Build();
  flatbuffers::FlatBufferBuilder fbb;

  ABSL_ASSERT_OK_AND_ASSIGN(
      auto trie,
      EntryListTrie<TestFieldsDecoder>::From(
          *flatbuffers::GetTemporaryPointer(fbb, result.ToFlatBuffer(fbb)),
          TestFieldsDecoder{SingleByteDecoder<char>{}}));
  auto trie_it = trie.begin();
  EXPECT_EQ((*trie_it).key, "first");
  {
    auto entry_it = (*trie_it).value.begin();
    ++entry_it;
    EXPECT_EQ(entry_it, (*trie_it).value.end());
  }

  ++trie_it;
  EXPECT_EQ((*trie_it).key, "second");
  {
    auto entry_it = (*trie_it).value.begin();
    ++entry_it;
    ++entry_it;
    EXPECT_EQ(entry_it, (*trie_it).value.end());
  }
  ++trie_it;
  EXPECT_EQ(trie_it, trie.end());
}

}  // namespace
}  // namespace subako_nlp::hamlex
