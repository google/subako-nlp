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

#include "subako_nlp/huffman_bpe/bpe.h"

#include <string>
#include <vector>

#include "absl/random/distributions.h"
#include "absl/random/random.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/huffman_bpe/huffman_code.h"

namespace subako_nlp {

TEST(BpeTest, BasicTestUtf8) {
  const std::vector<std::string> input = {"abcabcabc", "aaabbbccc", "abdedeabc",
                                          "abccabcc", "bbbaaabbbaaa"};
  const std::vector<std::string> expected{
      "abc_abc_abc", "aaabbbcc_c", "ab_de_de_abc", "abccabcc", "bbbaaabbbaaa"};

  std::vector<std::vector<std::string>> tokenized;
  ABSL_EXPECT_OK(BpeTokenize(input, 16, &tokenized));

  EXPECT_EQ(input.size(), tokenized.size());
  for (int i = 0; i < input.size(); ++i) {
    EXPECT_EQ(input[i], absl::StrJoin(tokenized[i], ""));
    EXPECT_EQ(expected[i], absl::StrJoin(tokenized[i], "_"));
  }

  std::vector<std::string> encoded;
  std::string huffman_code;
  ABSL_EXPECT_OK(BpeHuffmanEncode(input, &encoded, &huffman_code));
  EXPECT_EQ(input.size(), encoded.size());

  const HuffmanDecoder decoder(huffman_code);
  ABSL_EXPECT_OK(decoder.status());
  for (int i = 0; i < input.size(); ++i) {
    std::string decoded;
    ABSL_EXPECT_OK(decoder.Decode(encoded[i], &decoded));
    EXPECT_EQ(input[i], decoded);
  }
}

TEST(BpeTest, RandomTest) {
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
  for (int trial = 0; trial < 10; ++trial) {
    const int size = absl::Uniform(gen, 100, 1024);
    std::vector<std::string> input(size + 1);
    input[0] = "";
    for (int i = 1; i < size; ++i)
      input[i] = random_string(absl::Uniform(gen, 0, 256));

    std::vector<std::string> encoded;
    std::string huffman_code;
    ABSL_EXPECT_OK(BpeHuffmanEncode(input, &encoded, &huffman_code));
    EXPECT_EQ(input.size(), encoded.size());

    const HuffmanDecoder decoder(huffman_code);
    ABSL_EXPECT_OK(decoder.status());
    for (int i = 0; i < input.size(); ++i) {
      std::string decoded;
      ABSL_EXPECT_OK(decoder.Decode(encoded[i], &decoded));
      EXPECT_EQ(input[i], decoded);
    }
  }
}

TEST(BpeTest, BasicTestBinary) {
  // NOLINTNEXTLINE(build/namespaces): Required for ""s std::string literals.
  using namespace std::string_literals;

  const std::vector<std::string> input = {
      "\0\xff\x63\0\xff\x63\0\xff\x63"s, "\0\0\0\xff\xff\xff\x63\x63\x63"s,
      "\0\xff\x64\x65\x64\x65\0\xff\x63"s, "\0\xff\x63\x63\0\xff\x63\x63"s,
      "\xff\xff\xff\0\0\0\xff\xff\xff\0\0\0"s};
  const std::vector<std::string> expected{
      "\0\xff\x63_\0\xff\x63_\0\xff\x63"s, "\0\0\0\xff\xff\xff\x63_\x63_\x63"s,
      "\0\xff_\x64\x65_\x64\x65_\0\xff\x63"s, "\0\xff\x63\x63\0\xff\x63\x63"s,
      "\xff\xff\xff\0\0\0\xff\xff\xff\0\0\0"s};

  std::vector<std::vector<std::string>> tokenized;
  ABSL_EXPECT_OK(BpeTokenize(input, 16, &tokenized, /*input_is_utf8=*/false));

  EXPECT_EQ(input.size(), tokenized.size());
  for (int i = 0; i < input.size(); ++i) {
    EXPECT_EQ(input[i], absl::StrJoin(tokenized[i], ""));
    EXPECT_EQ(expected[i], absl::StrJoin(tokenized[i], "_"));
  }

  std::vector<std::string> encoded;
  std::string huffman_code;
  ABSL_EXPECT_OK(BpeHuffmanEncode(input, &encoded, &huffman_code,
                                  /*input_is_utf8=*/false));
  EXPECT_EQ(input.size(), encoded.size());

  const HuffmanDecoder decoder(huffman_code);
  ABSL_EXPECT_OK(decoder.status());
  for (int i = 0; i < input.size(); ++i) {
    std::string decoded;
    ABSL_EXPECT_OK(decoder.Decode(encoded[i], &decoded));
    EXPECT_EQ(input[i], decoded);
  }
}

}  // namespace subako_nlp
