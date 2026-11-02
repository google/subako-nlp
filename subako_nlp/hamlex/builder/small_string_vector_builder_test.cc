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

#include "subako_nlp/hamlex/builder/small_string_vector_builder.h"

#include <cstddef>
#include <string>
#include <utility>

#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/hamlex/decoders/small_string_vector.lite.fbs.h"
#include "subako_nlp/hamlex/decoders/small_string_vector_element_decoder.h"

namespace subako_nlp::hamlex {
namespace {

using ::absl_testing::IsOk;
using ::testing::Not;

TEST(SmallStringVectorBuilderTest, Basic) {
  SmallStringVectorBuilder builder{{"hello"}};
  builder.Add(absl::string_view{"world"});
  builder.Add(std::string("!"));
  ABSL_ASSERT_OK_AND_ASSIGN(const SmallStringVectorData data,
                            std::move(builder).Build());

  EXPECT_EQ(data.size(), 3);

  flatbuffers::FlatBufferBuilder fbb;
  const flatbuffers::Offset<SmallStringVectorFb> data_fb_offset =
      data.ToFlatBuffer(fbb);

  SmallStringVectorUint8ElementDecoder decoder{
      flatbuffers::GetTemporaryPointer(fbb, data_fb_offset)};

  absl::string_view encoded{"\0\1\2", 3};
  EXPECT_EQ(decoder.Decode(encoded), "hello");
  EXPECT_EQ(decoder.Decode(encoded), "world");
  EXPECT_EQ(decoder.Decode(encoded), "!");
}

TEST(SmallStringVectorBuilderTest, MaximumSize) {
  SmallStringVectorBuilder builder;
  const std::string str(100, 'x');
  for (std::size_t i = 0; i < 1000; ++i) builder.Add(str);
  EXPECT_THAT(std::move(builder).Build().status(), Not(IsOk()));
}

TEST(SmallStringSetBuilderTest, Basic) {
  SmallStringSetBuilder builder;
  builder.Add(absl::string_view{"hello"});
  builder.Add(absl::string_view{"hello"});
  builder.Add(absl::string_view{"world"});
  builder.Add(std::string("!"));
  ABSL_ASSERT_OK_AND_ASSIGN(const SmallStringSetData data,
                            std::move(builder).Build());

  EXPECT_EQ(data.size(), 3);
  EXPECT_THAT(data.Get("unknown").status(), Not(IsOk()));

  flatbuffers::FlatBufferBuilder fbb;
  const flatbuffers::Offset<SmallStringVectorFb> data_fb_offset =
      data.ToFlatBuffer(fbb);

  SmallStringVectorUint8ElementDecoder decoder{
      flatbuffers::GetTemporaryPointer(fbb, data_fb_offset)};

  std::string encoded_str;
  encoded_str += *data.Get("hello");
  encoded_str += *data.Get("world");
  encoded_str += *data.Get("!");
  absl::string_view encoded = encoded_str;
  EXPECT_EQ(decoder.Decode(encoded), "hello");
  EXPECT_EQ(decoder.Decode(encoded), "world");
  EXPECT_EQ(decoder.Decode(encoded), "!");
}

}  // namespace
}  // namespace subako_nlp::hamlex
