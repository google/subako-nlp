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

#include "subako_nlp/hamlex/builder/trie_builder.h"

#include <utility>

#include "absl/status/status_matchers.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "subako_nlp/hamlex/trie.h"

namespace subako_nlp::hamlex {

TEST(TrieBuilderTest, Basic) {
  TrieBuilder builder;
  builder.Add("a");
  builder.Add("ab");
  builder.Add("c");
  builder.Add("c");
  const TrieBuilderResult result = std::move(builder).Build();

  EXPECT_EQ(result.key(0), "a");
  EXPECT_EQ(result.key(1), "ab");
  EXPECT_EQ(result.key(2), "c");

  EXPECT_EQ(result.size(), 4);
  EXPECT_EQ(result.unique_size(), 3);

  Trie trie{result.data()};
  EXPECT_TRUE(trie.contains("a"));
  EXPECT_TRUE(trie.contains("ab"));
  EXPECT_TRUE(trie.contains("c"));
  EXPECT_FALSE(trie.contains("b"));
}

}  // namespace subako_nlp::hamlex
