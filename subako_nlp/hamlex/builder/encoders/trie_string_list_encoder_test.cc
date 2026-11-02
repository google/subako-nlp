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

#include "subako_nlp/hamlex/builder/encoders/trie_string_list_encoder.h"

#include <string>
#include <utility>

#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/hamlex/builder/trie_builder.h"
#include "subako_nlp/hamlex/decoders/trie_string_list_decoder.h"
#include "subako_nlp/hamlex/trie.h"

namespace subako_nlp::hamlex {
namespace {

using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::IsEmpty;
using ::testing::Not;

TEST(TrieStringListEncoderTest, Basic) {
  TrieBuilder trie_builder;
  trie_builder.Add("hello");
  trie_builder.Add("world");
  trie_builder.Add("");
  const TrieBuilderResult trie_builder_result = std::move(trie_builder).Build();

  TrieStringListEncoder encoder{Trie{trie_builder_result.data()}};
  std::string encoded_str;
  ABSL_EXPECT_OK(encoder.Encode({"hello", "world"}, encoded_str));
  ABSL_EXPECT_OK(encoder.Encode({"world"}, encoded_str));
  ABSL_EXPECT_OK(encoder.Encode({""}, encoded_str));

  absl::string_view encoded = encoded_str;
  TrieStringListDecoder decoder{Trie{trie_builder_result.data()}};
  {
    TrieStringListDecoder::DecoderIteratorRange items = decoder.Decode(encoded);
    EXPECT_EQ(items.size(), 2);
    EXPECT_THAT(items, ElementsAre(Eq("hello"), Eq("world")));

    EXPECT_EQ(items.begin(), items.begin());
    EXPECT_THAT(items.begin(), Not(Eq(items.end())));
    EXPECT_EQ(items.begin()->c_str(), absl::string_view("hello"));
  }
  {
    TrieStringListDecoder::DecoderIteratorRange items = decoder.Decode(encoded);
    EXPECT_EQ(items.size(), 1);
    EXPECT_THAT(items, ElementsAre(Eq("world")));
  }
  {
    TrieStringListDecoder::DecoderIteratorRange items = decoder.Decode(encoded);
    EXPECT_EQ(items.size(), 1);
    EXPECT_THAT(items, ElementsAre(Eq("")));
  }
  EXPECT_THAT(encoded, IsEmpty());
}

}  // namespace
}  // namespace subako_nlp::hamlex
