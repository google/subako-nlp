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

#include "subako_nlp/hamlex/trie_map.h"

#include <iterator>
#include <optional>
#include <ostream>
#include <string>
#include <vector>

#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/hamlex/testing/trie_data.h"
#include "subako_nlp/hamlex/trie.h"

namespace subako_nlp::hamlex {
namespace {

using ::subako_nlp::hamlex_testing::BuildTrieDataWithIdMapping;
using ::subako_nlp::hamlex_testing::TrieDataWithIdMapping;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::Field;
using ::testing::IsEmpty;
using ::testing::Optional;

// "Decodes" the ID by returning ID²;
struct SquareIdDecoder {
  using value_type = int;

  int Decode(Trie::Id id) const { return id * id; }
};
static_assert(std::forward_iterator<TrieMap<SquareIdDecoder>::iterator>);

// An owned trie map element, used because `TrieMap<...>::Value` cannot outlive
// the iterator.
struct TrieValue {
  explicit TrieValue(TrieMap<SquareIdDecoder>::Value value)
      : key(value.key), value(value.value) {}
  std::string key;
  int value;
};

std::ostream& operator<<(std::ostream& out, const TrieValue& x) {
  return out << x.key << "→" << x.value;
}

auto TrieMapValueFor(const TrieDataWithIdMapping& trie_data,
                     absl::string_view key) -> auto {
  return AllOf(Field("key", &TrieValue::key, Eq(key)),
               Field("value", &TrieValue::value,
                     Eq(SquareIdDecoder{}.Decode(trie_data.id(key)))));
}

std::vector<TrieValue> SearchResultsToVector(
    const TrieMap<SquareIdDecoder>::SearchResults& results) {
  std::vector<TrieValue> result;
  for (const TrieMap<SquareIdDecoder>::Value& value : results) {
    result.emplace_back(value);
  }
  return result;
}

TEST(TrieTest, GetAllTest) {
  const TrieDataWithIdMapping trie_data =
      BuildTrieDataWithIdMapping({"a", "ab", "b", "bc"});
  const TrieMap<SquareIdDecoder> trie{Trie{trie_data.data()},
                                      SquareIdDecoder{}};
  std::vector<TrieValue> values;
  for (const TrieMap<SquareIdDecoder>::Value& value : trie) {
    values.emplace_back(value);
  }
  EXPECT_THAT(values, ElementsAre(TrieMapValueFor(trie_data, "a"),
                                  TrieMapValueFor(trie_data, "ab"),
                                  TrieMapValueFor(trie_data, "b"),
                                  TrieMapValueFor(trie_data, "bc")));
}

TEST(TrieTest, GetTest) {
  const TrieDataWithIdMapping trie_data =
      BuildTrieDataWithIdMapping({"a", "ab", "b", "bc"});
  const TrieMap<SquareIdDecoder> trie{Trie{trie_data.data()},
                                      SquareIdDecoder{}};

  const int id = trie_data.id("ab");
  EXPECT_THAT(trie["ab"], Optional(id * id));
  EXPECT_THAT(trie["c"], Eq(std::nullopt));
}

TEST(TrieTest, ContainsTest) {
  const TrieDataWithIdMapping trie_data =
      BuildTrieDataWithIdMapping({"a", "ab"});
  const TrieMap<SquareIdDecoder> trie{Trie{trie_data.data()},
                                      SquareIdDecoder{}};
  EXPECT_TRUE(trie.contains("a"));
  EXPECT_TRUE(trie.contains("ab"));
  EXPECT_FALSE(trie.contains("abc"));
  EXPECT_FALSE(trie.contains("b"));
}

TEST(TrieTest, SizeTest) {
  const TrieDataWithIdMapping trie_data =
      BuildTrieDataWithIdMapping({"a", "ab"});
  const TrieMap<SquareIdDecoder> trie{Trie{trie_data.data()},
                                      SquareIdDecoder{}};
  EXPECT_FALSE(trie.empty());
  EXPECT_EQ(trie.size(), 2);
}

TEST(TrieTest, SearchSizeTest) {
  const TrieDataWithIdMapping trie_data =
      BuildTrieDataWithIdMapping({"a", "ab"});
  const TrieMap<SquareIdDecoder> trie{Trie{trie_data.data()},
                                      SquareIdDecoder{}};

  const auto search = trie.PrefixSearch("abc");
  EXPECT_EQ(search.size(), 2);
}

TEST(TrieTest, SearchEmptyTest) {
  const TrieDataWithIdMapping trie_data =
      BuildTrieDataWithIdMapping({"a", "ab"});
  const TrieMap<SquareIdDecoder> trie{Trie{trie_data.data()},
                                      SquareIdDecoder{}};

  const auto search = trie.PrefixSearch("c");
  EXPECT_EQ(search.size(), 0);
  EXPECT_TRUE(search.empty());
}

TEST(TrieTest, PrefixSearchTest) {
  const TrieDataWithIdMapping trie_data =
      BuildTrieDataWithIdMapping({"a", "ab", "b", "bc"});
  const TrieMap<SquareIdDecoder> trie{Trie{trie_data.data()},
                                      SquareIdDecoder{}};
  {
    auto search = trie.PrefixSearch("abc");
    const std::vector<TrieValue> results = SearchResultsToVector(search);
    EXPECT_THAT(results, ElementsAre(TrieMapValueFor(trie_data, "a"),
                                     TrieMapValueFor(trie_data, "ab")));
  }
  {
    auto search = trie.PrefixSearch("c");
    const std::vector<TrieValue> results = SearchResultsToVector(search);
    EXPECT_THAT(results, IsEmpty());
  }
}

TEST(TrieTest, PredictiveSearchTest) {
  const TrieDataWithIdMapping trie_data =
      BuildTrieDataWithIdMapping({"a", "ab", "b", "bc"});
  const TrieMap<SquareIdDecoder> trie{Trie{trie_data.data()},
                                      SquareIdDecoder{}};
  {
    const auto search = trie.PredictiveSearch("a");
    const std::vector<TrieValue> results = SearchResultsToVector(search);
    EXPECT_THAT(results, ElementsAre(TrieMapValueFor(trie_data, "a"),
                                     TrieMapValueFor(trie_data, "ab")));
  }
  {
    const auto search = trie.PredictiveSearch("");
    const std::vector<TrieValue> results = SearchResultsToVector(search);
    EXPECT_THAT(results, ElementsAre(TrieMapValueFor(trie_data, "a"),
                                     TrieMapValueFor(trie_data, "ab"),
                                     TrieMapValueFor(trie_data, "b"),
                                     TrieMapValueFor(trie_data, "bc")));
  }
  {
    const auto search = trie.PrefixSearch("c");
    const std::vector<TrieValue> results = SearchResultsToVector(search);
    EXPECT_THAT(results, IsEmpty());
  }
}

TEST(TrieTest, PostfixIncrementTest) {
  const TrieDataWithIdMapping trie_data =
      BuildTrieDataWithIdMapping({"a", "b"});
  const TrieMap<SquareIdDecoder> trie{Trie{trie_data.data()},
                                      SquareIdDecoder{}};

  auto it = trie.begin();
  auto result = it++;
  EXPECT_EQ((*result).key, "a");
  EXPECT_EQ((*result).value, SquareIdDecoder{}.Decode(trie_data.id("a")));
  EXPECT_EQ((*it).key, "b");
  EXPECT_EQ((*it).value, SquareIdDecoder{}.Decode(trie_data.id("b")));
}

}  // namespace
}  // namespace subako_nlp::hamlex
