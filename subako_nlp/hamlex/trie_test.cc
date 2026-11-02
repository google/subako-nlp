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

#include "subako_nlp/hamlex/trie.h"

#include <cstdint>
#include <string>
#include <vector>

#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/hamlex/testing/trie_data.h"

namespace subako_nlp::hamlex {
namespace {

using ::subako_nlp::hamlex_testing::BuildTrieData;
using ::subako_nlp::hamlex_testing::TrieData;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::Field;
using ::testing::IsEmpty;
using ::testing::Not;

// An owned trie value, used because `Trie::Value` cannot outlive the iterator.
struct TrieValue {
  explicit TrieValue(Trie::Value value) : key(value.key), id(value.id) {}

  std::string key;
  std::uint32_t id;
};

std::vector<TrieValue> SearchResultsToVector(
    const Trie::SearchResults& results) {
  std::vector<TrieValue> result;
  for (const Trie::Value& value : results) result.emplace_back(value);
  return result;
}

auto KeyEq(absl::string_view key) -> auto {
  return Field("key", &TrieValue::key, Eq(key));
}

TEST(TrieTest, GetAllTest) {
  const TrieData trie_data = BuildTrieData({"a", "ab", "b", "bc"});
  const Trie trie{trie_data.data()};
  std::vector<TrieValue> values;
  for (const Trie::Value& value : trie) values.emplace_back(value);
  EXPECT_THAT(values,
              ElementsAre(KeyEq("a"), KeyEq("ab"), KeyEq("b"), KeyEq("bc")));
}

TEST(TrieTest, GetTest) {
  const TrieData trie_data = BuildTrieData({"a", "ab", "b", "bc"});
  const Trie trie{trie_data.data()};

  const Trie::Id a_id = trie["a"];
  ASSERT_THAT(a_id, Not(Eq(Trie::kInvalidId)));
  EXPECT_THAT(trie[a_id], Eq("a"));

  EXPECT_THAT(trie["c"], Eq(Trie::kInvalidId));
}

TEST(TrieTest, ContainsTest) {
  const TrieData trie_data = BuildTrieData({"a", "ab"});
  const Trie trie{trie_data.data()};
  EXPECT_TRUE(trie.contains("a"));
  EXPECT_TRUE(trie.contains("ab"));
  EXPECT_FALSE(trie.contains("abc"));
  EXPECT_FALSE(trie.contains("b"));
}

TEST(TrieTest, SizeTest) {
  const TrieData trie_data = BuildTrieData({"a", "ab"});
  const Trie trie{trie_data.data()};
  EXPECT_FALSE(trie.empty());
  EXPECT_EQ(trie.size(), 2);
}

TEST(TrieTest, SearchSizeTest) {
  const TrieData trie_data = BuildTrieData({"a", "ab"});
  const Trie trie{trie_data.data()};

  const auto search = trie.PrefixSearch("abc");
  EXPECT_EQ(search.size(), 2);
}

TEST(TrieTest, SearchEmptyTest) {
  const TrieData trie_data = BuildTrieData({"a", "ab"});
  const Trie trie{trie_data.data()};

  const auto search = trie.PrefixSearch("c");
  EXPECT_EQ(search.size(), 0);
  EXPECT_TRUE(search.empty());
}

TEST(TrieTest, PrefixSearchTest) {
  const TrieData trie_data = BuildTrieData({"a", "ab", "b", "bc"});
  const Trie trie{trie_data.data()};
  {
    auto search = trie.PrefixSearch("abc");
    const std::vector<TrieValue> results = SearchResultsToVector(search);
    EXPECT_THAT(results, ElementsAre(KeyEq("a"), KeyEq("ab")));
  }
  {
    auto search = trie.PrefixSearch("c");
    const std::vector<TrieValue> results = SearchResultsToVector(search);
    EXPECT_THAT(results, IsEmpty());
  }
}

TEST(TrieTest, PredictiveSearchTest) {
  const TrieData trie_data = BuildTrieData({"a", "ab", "b", "bc"});
  const Trie trie{trie_data.data()};
  {
    const auto search = trie.PredictiveSearch("a");
    const std::vector<TrieValue> results = SearchResultsToVector(search);
    EXPECT_THAT(results, ElementsAre(KeyEq("a"), KeyEq("ab")));
  }
  {
    const auto search = trie.PredictiveSearch("");
    const std::vector<TrieValue> results = SearchResultsToVector(search);
    EXPECT_THAT(results,
                ElementsAre(KeyEq("a"), KeyEq("ab"), KeyEq("b"), KeyEq("bc")));
  }
  {
    const auto search = trie.PrefixSearch("c");
    const std::vector<TrieValue> results = SearchResultsToVector(search);
    EXPECT_THAT(results, IsEmpty());
  }
}

TEST(TrieTest, PostfixIncrementBeginTest) {
  const TrieData trie_data = BuildTrieData({"a", "b"});
  const Trie trie{trie_data.data()};

  auto it = trie.begin();
  auto result = it++;
  EXPECT_EQ((*result).key, "a");
  EXPECT_EQ((*it).key, "b");
}

TEST(TrieTest, PostfixIncrementPrefixSearchTest) {
  const TrieData trie_data = BuildTrieData({"a", "ab"});
  const Trie trie{trie_data.data()};

  Trie::SearchResults search_results = trie.PrefixSearch("abc");
  auto it = search_results.begin();
  EXPECT_EQ((*it).key, "a");
  auto result = it++;
  EXPECT_EQ((*result).key, "a");
  EXPECT_EQ((*it).key, "ab");
}

}  // namespace
}  // namespace subako_nlp::hamlex
