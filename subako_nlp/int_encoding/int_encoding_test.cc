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

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <string>
#include <vector>

#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "benchmark/benchmark.h"
#include "gloop/util/random/shared_bit_gen.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/int_encoding/int_decode.h"
#include "subako_nlp/int_encoding/int_encode.h"

namespace subako_nlp {
namespace {

using ::testing::ElementsAreArray;
using ::testing::IsEmpty;
using ::testing::Pair;

TEST(CodingTest, Varint32Test) {
  for (int i = 0; i < 100; ++i) {
    std::vector<std::uint32_t> expected, result;
    for (std::uint32_t i = 0; i < (32 * 32); i++) {
      const std::uint32_t v = (i / 32) << (i % 32);
      expected.push_back(v);
    }

    std::shuffle(expected.begin(), expected.end(), util_random::SharedBitGen());

    std::string s;
    for (const auto v : expected) {
      EncodeVarint32(&s, v);
    }

    absl::string_view input = s;
    for (std::uint32_t i = 0; i < (32 * 32); i++) {
      std::uint32_t v = 0;
      EXPECT_TRUE(DecodeVarint32(&input, &v));
      result.push_back(v);
    }
    EXPECT_TRUE(input.empty());
    EXPECT_EQ(expected, result);
  }
}

TEST(CodingTest, Varint64Test) {
  for (int i = 0; i < 100; ++i) {
    std::vector<std::uint64_t> expected, result;
    for (std::uint64_t i = 0; i < (64 * 64); i++) {
      const std::uint64_t v = (i / 64) << (i % 64);
      expected.push_back(v);
    }

    std::shuffle(expected.begin(), expected.end(), util_random::SharedBitGen());

    std::string s;
    for (const auto v : expected) {
      EncodeVarint64(&s, v);
    }

    absl::string_view input = s;
    for (std::uint64_t i = 0; i < (64 * 64); i++) {
      std::uint64_t v = 0;
      EXPECT_TRUE(DecodeVarint64(&input, &v));
      result.push_back(v);
    }
    EXPECT_TRUE(input.empty());
    EXPECT_EQ(expected, result);
  }
}

TEST(CodingTest, Uint24) {
  std::uint8_t encoded[3];
  for (const std::uint32_t num : {0, 3, 0x7f24f9}) {
    EncodeUint24(encoded, num);
    EXPECT_EQ(DecodeUint24(encoded), num);
  }
}

TEST(CodingTest, UintN) {
  constexpr std::uint_fast8_t kNumBitsPerElement = 17;
  static const std::array<std::uint32_t, 5> kElements = {
      7, (1 << 12) + 300, 1 << 16, (1 << 16) + 1, (1 << 16) + 235,
  };
  constexpr std::size_t kTotalBits = kElements.size() * kNumBitsPerElement;
  std::array<std::uint8_t, kTotalBits / 8 + (kTotalBits % 8 == 0 ? 0 : 1)>
      encoded = {0};
  ASSERT_EQ(encoded.size(), 11);  // 17 * 5 = 85 (11 bytes = 88).
  for (int i = 0; i < kElements.size(); ++i) {
    EncodeUintN(encoded.data(), i, kElements[i], kNumBitsPerElement);
  }
  for (int i = 0; i < kElements.size(); ++i) {
    EXPECT_EQ(kElements[i], DecodeUintN(encoded.data(), i, kNumBitsPerElement))
        << "i=" << i;
  }
}

TEST(CodingTest, Uint32ArrayWithSentinelBit) {
  static const std::array<std::uint32_t, 5> kElements = {
      7, (1 << 12) + 300, 1 << 16, (1 << 16) + 1, (1 << 16) + 235,
  };
  std::string out;
  ABSL_ASSERT_OK(
      EncodeUint32ArrayWithSentinelBit(&out, absl::MakeSpan(kElements)));

  {
    absl::string_view rest = out;
    std::vector<std::uint32_t> decoded;
    DecodeUint32ArrayWithSentinelBit(&rest, std::back_inserter(decoded));
    EXPECT_THAT(rest, IsEmpty());
    EXPECT_THAT(decoded, ElementsAreArray(kElements));
  }
  {
    EXPECT_THAT(DecodeUint32ArrayWithSentinelBit(out),
                ElementsAreArray(kElements));
  }

  EXPECT_THAT(FindUint32ArrayWithSentinelBitSizeAndEnd(out),
              Pair(5, out.size()));
}

void BM_EncodeUintN(benchmark::State& state) {
  constexpr std::uint_fast8_t kNumBitsPerElement = 22;
  static const std::array<std::uint32_t, 6> kElements = {7,
                                                         (1 << 12) + 300,
                                                         1 << 16,
                                                         (1 << 16) + 1,
                                                         (1 << 16) + 235,
                                                         (1 << 22) - 1};
  constexpr std::size_t kTotalBits = kElements.size() * kNumBitsPerElement;
  constexpr std::size_t kArraySize =
      kTotalBits / 8 + (kTotalBits % 8 == 0 ? 0 : 1);
  for (auto _ : state) {
    std::uint8_t encoded[kArraySize] = {0};
    for (std::size_t i = 0; i < kElements.size(); ++i) {
      benchmark::DoNotOptimize(i);
      EncodeUintN(encoded, i, kElements[i], kNumBitsPerElement);
    }
  }
}

void BM_DecodeUintN(benchmark::State& state) {
  constexpr std::uint_fast8_t kNumBitsPerElement = 22;
  static const std::array<std::uint32_t, 6> kElements = {7,
                                                         (1 << 12) + 300,
                                                         1 << 16,
                                                         (1 << 16) + 1,
                                                         (1 << 16) + 235,
                                                         (1 << 22) - 1};
  constexpr std::size_t kTotalBits = kElements.size() * kNumBitsPerElement;
  constexpr std::size_t kArraySize =
      kTotalBits / 8 + (kTotalBits % 8 == 0 ? 0 : 1);
  std::uint8_t encoded[kArraySize] = {0};
  for (std::size_t i = 0; i < kElements.size(); ++i) {
    EncodeUintN(encoded, i, kElements[i], kNumBitsPerElement);
  }
  for (auto _ : state) {
    for (std::size_t i = 0; i < kArraySize; ++i) {
      benchmark::DoNotOptimize(DecodeUintN(encoded, i, kNumBitsPerElement));
    }
  }
}

BENCHMARK(BM_EncodeUintN);
BENCHMARK(BM_DecodeUintN);

}  // namespace
}  // namespace subako_nlp
