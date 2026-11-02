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

#include "subako_nlp/huffman_bpe/huffman_code.h"

#include <string>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/random/distributions.h"
#include "absl/random/random.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"

namespace subako_nlp {

TEST(HuffmanCodeTest, BasicTest) {
  const absl::btree_map<std::string, int> kSymbols = {
      {"a", 10}, {"b", 9}, {"c", 8}, {"d", 7}, {"e", 6}, {"f", 6}, {"g", 5}};

  std::string serialized;
  ABSL_EXPECT_OK(BuildHuffmanCode(kSymbols, &serialized));

  const HuffmanEncoder encoder(serialized);
  ABSL_EXPECT_OK(encoder.status());

  const HuffmanDecoder decoder(serialized);
  ABSL_EXPECT_OK(decoder.status());

  std::string encoded, decoded;

  ABSL_EXPECT_OK(encoder.Encode({"a"}, &encoded));
  ABSL_EXPECT_OK(decoder.Decode(encoded, &decoded));
  EXPECT_EQ(decoded, "a");

  ABSL_EXPECT_OK(encoder.Encode({"a", "b", "c"}, &encoded));
  ABSL_EXPECT_OK(decoder.Decode(encoded, &decoded));
  EXPECT_EQ(decoded, "abc");

  ABSL_EXPECT_OK(encoder.Encode({"f", "e", "a", "a", "b", "c", "c"}, &encoded));
  ABSL_EXPECT_OK(decoder.Decode(encoded, &decoded));
  EXPECT_EQ(decoded, "feaabcc");

  // Empty value.
  ABSL_EXPECT_OK(encoder.Encode({}, &encoded));
  EXPECT_FALSE(encoded.empty());
  ABSL_EXPECT_OK(decoder.Decode(encoded, &decoded));
  EXPECT_EQ(decoded, "");
}

TEST(HuffmanDecoder, RandomTest) {
  absl::BitGen gen;
  auto random_string = [&gen](int size) {
    constexpr absl::string_view kAlphabet =
        "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ-_";
    std::string s(size, '\0');
    for (char& c : s) {
      c = kAlphabet[absl::Uniform<size_t>(gen, 0, kAlphabet.size())];
    }
    return s;
  };

  std::string encoded, decoded;
  for (int size = 32; size <= 32768; size *= 2) {
    for (int n = 0; n < 16; ++n) {
      absl::btree_map<std::string, int> counts;
      while (counts.size() < size) {
        const auto s = random_string(absl::Uniform(gen, 1, 64));
        counts[s] = absl::Uniform(gen, 1, 65536);
      }

      std::string serialized;
      ABSL_EXPECT_OK(BuildHuffmanCode(counts, &serialized));
      std::vector<std::string> v;
      for (const auto& it : counts) v.push_back(it.first);

      const HuffmanEncoder encoder(serialized);
      ABSL_EXPECT_OK(encoder.status());

      const HuffmanDecoder decoder(serialized);
      ABSL_EXPECT_OK(decoder.status());

      for (int iter = 0; iter < 100; ++iter) {
        std::vector<std::string> input;
        const int input_size = absl::Uniform(gen, 1, 64);
        for (int i = 0; i < input_size; ++i)
          input.push_back(
              v[absl::Uniform(gen, 0, static_cast<int>(counts.size()))]);

        ABSL_EXPECT_OK(encoder.Encode(input, &encoded));
        ABSL_EXPECT_OK(decoder.Decode(encoded, &decoded));
        EXPECT_EQ(decoded, absl::StrJoin(input, ""));
      }
    }
  }
}

}  // namespace subako_nlp
