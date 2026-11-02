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

#include "subako_nlp/int_encoding/varint_uint8_splitter.h"

#include <string>

#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/int_encoding/int_encode.h"

namespace subako_nlp::test {
namespace {

using ::testing::ElementsAre;

TEST(VarintUint8SplitterTest, Basic) {
  std::string first;
  for (int i = 100; i < 200; ++i) EncodeVarint32(&first, i);

  std::string second;
  for (int i = 17000; i < 17100; ++i) EncodeVarint32(&second, i);

  std::string third;
  for (int i = (1 << 28); i < (1 << 28) + 4; ++i) EncodeVarint32(&third, i);

  constexpr absl::string_view kSeparator{"\0", 1};
  std::string joined = absl::StrCat(first, kSeparator, second, kSeparator,
                                    third, kSeparator, kSeparator);
  EXPECT_THAT(VarintUint8Splitter(joined, 0),
              ElementsAre(first, second, third, "", ""));
}

}  // namespace
}  // namespace subako_nlp::test
