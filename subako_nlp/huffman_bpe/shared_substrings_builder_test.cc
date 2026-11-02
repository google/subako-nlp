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

#include "subako_nlp/huffman_bpe/shared_substrings_builder.h"

#include <string>

#include "absl/status/status_matchers.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace subako_nlp {
namespace {

TEST(SharedSubstringsBuilderTest, BasicTest) {
  std::string out;
  SharedSubstringsBuilder b(9, &out);

  EXPECT_EQ(b.Add("ab"), 0);       // ab
  EXPECT_EQ(b.Add("a"), 0);        // ab
  EXPECT_EQ(b.Add("ab"), 0);       // ab
  EXPECT_EQ(b.Add("cd"), 2);       // abcd
  EXPECT_EQ(b.Add("bc"), 1);       // abcd
  EXPECT_EQ(b.Add("abcdefg"), 4);  // abcdabcdefg
  EXPECT_EQ(b.Add("bcda"), 1);     // abcdabcdefg
  EXPECT_EQ(out, "abcdabcdefg");
}

}  // namespace
}  // namespace subako_nlp
