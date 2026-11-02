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

#include "subako_nlp/hamlex/entry_list_trie.h"

#include <array>
#include <string>

#include "absl/status/status_matchers.h"
#include "absl/strings/str_join.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/hamlex/builder/list_offsets_builder.h"
#include "subako_nlp/hamlex/decoders/single_byte_decoder.h"
#include "subako_nlp/hamlex/field_decoder.h"
#include "subako_nlp/hamlex/testing/trie_data.h"
#include "subako_nlp/int_encoding/int_encode.h"

namespace subako_nlp::hamlex {
namespace {

using ::subako_nlp::hamlex_testing::BuildTrieDataWithIdMapping;
using ::testing::VariantWith;

using TestFieldsDecoder =
    FieldsDecoder<FieldDecoder</*Id=*/0, SingleByteDecoder<char>>>;

TEST(EntryListTrieTest, BasicTest) {
  const auto trie_data = BuildTrieDataWithIdMapping({"a", "b", "c"});

  std::array<std::string, 3> encoded_entries;
  {
    std::string& entry_data = encoded_entries[trie_data.id("a")];
    EncodeVarint32(&entry_data, 0b1);
    entry_data += 'A';
  }
  {
    std::string& entry_data = encoded_entries[trie_data.id("b")];
    EncodeVarint32(&entry_data, 0b1);
    entry_data += 'B';
  }
  {
    // Encode a reference to A.
    std::string& entry_data = encoded_entries[trie_data.id("c")];
    EncodeVarint32(&entry_data, trie_data.id("a"));
  }

  const std::string entries_data = absl::StrJoin(encoded_entries, "");
  const ListOffsetsBuilderResult list_offsets_data =
      BuildListOffsetsFromStrings(encoded_entries);

  ABSL_ASSERT_OK_AND_ASSIGN(
      auto entry_list_trie,
      EntryListTrie<TestFieldsDecoder>::From(
          trie_data.data(), TestFieldsDecoder{SingleByteDecoder<char>{}},
          entries_data, list_offsets_data.data()));

  auto it = entry_list_trie.begin();
  EXPECT_EQ((*it).key, "a");
  EXPECT_THAT((*it).value.begin()->begin()->value(), VariantWith<char>('A'));

  ++it;
  EXPECT_EQ((*it).key, "b");
  EXPECT_THAT((*it).value.begin()->begin()->value(), VariantWith<char>('B'));

  ++it;
  EXPECT_EQ((*it).key, "c");
  EXPECT_THAT((*it).value.begin()->begin()->value(), VariantWith<char>('A'));

  ++it;
  EXPECT_EQ(it, entry_list_trie.end());
}

}  // namespace
}  // namespace subako_nlp::hamlex
