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

#include "subako_nlp/int_encoding/elias_fano_validation.h"

#include <cstdint>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/types/span.h"
#include "gloop/util/coding/elias_fano/coding.h"
#include "gloop/util/coding/elias_fano/options.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"

namespace subako_nlp {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;

TEST(EliasFanoValidationTest, AcceptsValidBuffers) {
  {
    elias_fano::Encoder2 encoder(elias_fano::Options::ONES);
    ABSL_ASSERT_OK_AND_ASSIGN(std::string encoded, encoder.FinalizeToStr());
    ABSL_ASSERT_OK_AND_ASSIGN(
        elias_fano::Options opts,
        ValidateEliasFanoHeaderAndMinSize(absl::MakeSpan(encoded)));
    EXPECT_EQ(opts.size(), 0u);
    EXPECT_EQ(opts.max_value(), 0u);
  }
  {
    elias_fano::Encoder2 encoder(static_cast<elias_fano::Options::Index>(
        elias_fano::Options::ONES | elias_fano::Options::ZEROS));
    ASSERT_TRUE(encoder.Append(3));
    ASSERT_TRUE(encoder.Append(10));
    ASSERT_TRUE(encoder.Append(42));
    ABSL_ASSERT_OK_AND_ASSIGN(std::string encoded, encoder.FinalizeToStr());
    ABSL_ASSERT_OK_AND_ASSIGN(
        elias_fano::Options opts,
        ValidateEliasFanoHeaderAndMinSize(absl::MakeSpan(encoded)));
    EXPECT_EQ(opts.size(), 3u);
    EXPECT_EQ(opts.max_value(), 42u);
  }
}

TEST(EliasFanoValidationTest, RejectsInvalidHeadersAndTruncatedBuffers) {
  // Empty buffer.
  EXPECT_THAT(ValidateEliasFanoHeaderAndMinSize(absl::Span<const char>()),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Unsupported version (version 1 header padded to 64 bytes).
  {
    std::vector<char> v1(64, 0);
    v1[0] = 1;
    EXPECT_THAT(ValidateEliasFanoHeaderAndMinSize(v1),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Unsupported version (version 2 header padded to 64 bytes).
  {
    std::vector<char> v2(64, 0);
    v2[0] = 2;
    EXPECT_THAT(ValidateEliasFanoHeaderAndMinSize(v2),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Unknown index flags (must have bits() > 64 so Options::indexes() preserves
  // the index field).
  {
    std::vector<char> bad_index(64, 0);
    bad_index[0] = 3;   // VERSION3
    bad_index[1] = 4;   // unknown index bit (valid mask is 0x3)
    bad_index[2] = 40;  // size = 40
    bad_index[3] = 40;  // max_value = 40 => bits() = 80 > 64
    EXPECT_THAT(ValidateEliasFanoHeaderAndMinSize(bad_index),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Empty array with non-zero max_value.
  {
    std::vector<char> bad_empty(64, 0);
    bad_empty[0] = 3;   // VERSION3
    bad_empty[1] = 0;   // index = NONE
    bad_empty[2] = 0;   // size = 0
    bad_empty[3] = 10;  // max_value = 10
    EXPECT_THAT(ValidateEliasFanoHeaderAndMinSize(bad_empty),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Truncated valid buffer.
  {
    elias_fano::Encoder2 encoder(elias_fano::Options::ONES);
    for (std::uint64_t i = 0; i < 100; ++i) {
      ASSERT_TRUE(encoder.Append(i * 10));
    }
    ABSL_ASSERT_OK_AND_ASSIGN(std::string encoded, encoder.FinalizeToStr());
    ASSERT_GT(encoded.size(), 10u);
    EXPECT_THAT(ValidateEliasFanoHeaderAndMinSize(
                    absl::MakeSpan(encoded.data(), encoded.size() - 1)),
                StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(ValidateEliasFanoHeaderAndMinSize(absl::MakeSpan(encoded)),
                IsOk());
  }
}

TEST(EliasFanoValidationTest, EnforcesRequiredIndexesAboveMaxBitsNoIndex) {
  auto encode = [](elias_fano::Options::Index index, int count) {
    elias_fano::Encoder2 encoder(index);
    for (int i = 0; i < count; ++i) {
      EXPECT_TRUE(encoder.Append(static_cast<std::uint64_t>(i) * 10));
    }
    return encoder.FinalizeToStr();
  };

  // Small buffers (bits() <= kMaxBitsNoIndex) never carry skip indexes, so
  // required index flags are accepted.
  for (const int count : {0, 3}) {
    ABSL_ASSERT_OK_AND_ASSIGN(const std::string small,
                              encode(elias_fano::Options::NONE, count));
    ABSL_ASSERT_OK_AND_ASSIGN(
        const elias_fano::Options opts,
        ValidateEliasFanoHeaderAndMinSize(absl::MakeSpan(small)));
    ASSERT_LE(opts.bits(), elias_fano::Options::kMaxBitsNoIndex);
    for (const int required :
         {elias_fano::Options::NONE, elias_fano::Options::ONES,
          elias_fano::Options::ZEROS, elias_fano::Options::ALL}) {
      EXPECT_THAT(ValidateEliasFanoHeaderAndMinSize(absl::MakeSpan(small),
                                                    "small", required),
                  IsOk());
    }
  }

  // Larger buffers (bits() > kMaxBitsNoIndex) must contain every required
  // index flag.
  ABSL_ASSERT_OK_AND_ASSIGN(const std::string none,
                            encode(elias_fano::Options::NONE, 100));
  ABSL_ASSERT_OK_AND_ASSIGN(const std::string ones,
                            encode(elias_fano::Options::ONES, 100));
  ABSL_ASSERT_OK_AND_ASSIGN(const std::string zeros,
                            encode(elias_fano::Options::ZEROS, 100));
  ABSL_ASSERT_OK_AND_ASSIGN(const std::string all,
                            encode(elias_fano::Options::ALL, 100));
  ABSL_ASSERT_OK_AND_ASSIGN(
      const elias_fano::Options none_opts,
      ValidateEliasFanoHeaderAndMinSize(absl::MakeSpan(none)));
  ASSERT_GT(none_opts.bits(), elias_fano::Options::kMaxBitsNoIndex);

  EXPECT_THAT(ValidateEliasFanoHeaderAndMinSize(absl::MakeSpan(none), "none",
                                                elias_fano::Options::ONES),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ValidateEliasFanoHeaderAndMinSize(absl::MakeSpan(none), "none",
                                                elias_fano::Options::ZEROS),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ValidateEliasFanoHeaderAndMinSize(absl::MakeSpan(ones), "ones",
                                                elias_fano::Options::ONES),
              IsOk());
  EXPECT_THAT(ValidateEliasFanoHeaderAndMinSize(absl::MakeSpan(ones), "ones",
                                                elias_fano::Options::ZEROS),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ValidateEliasFanoHeaderAndMinSize(absl::MakeSpan(ones), "ones",
                                                elias_fano::Options::ALL),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ValidateEliasFanoHeaderAndMinSize(absl::MakeSpan(zeros), "zeros",
                                                elias_fano::Options::ZEROS),
              IsOk());
  EXPECT_THAT(ValidateEliasFanoHeaderAndMinSize(absl::MakeSpan(zeros), "zeros",
                                                elias_fano::Options::ONES),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ValidateEliasFanoHeaderAndMinSize(absl::MakeSpan(zeros), "zeros",
                                                elias_fano::Options::ALL),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ValidateEliasFanoHeaderAndMinSize(absl::MakeSpan(all), "all",
                                                elias_fano::Options::ALL),
              IsOk());
}

}  // namespace
}  // namespace subako_nlp
