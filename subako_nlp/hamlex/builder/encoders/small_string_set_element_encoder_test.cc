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

#include "subako_nlp/hamlex/builder/encoders/small_string_set_element_encoder.h"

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
#include "subako_nlp/hamlex/builder/small_string_vector_builder.h"
#include "subako_nlp/hamlex/decoders/small_string_vector.lite.fbs.h"
#include "subako_nlp/hamlex/decoders/small_string_vector_element_decoder.h"

namespace subako_nlp::hamlex {
namespace {

using ::absl_testing::IsOk;
using ::testing::IsEmpty;
using ::testing::Not;

TEST(SmallStringSetElementEncoderTest, Basic) {
  SmallStringSetBuilder builder;
  builder.Add(absl::string_view{"hello"});
  builder.Add(absl::string_view{"world"});
  ABSL_ASSERT_OK_AND_ASSIGN(const SmallStringSetData data,
                            std::move(builder).Build());

  ABSL_ASSERT_OK_AND_ASSIGN(auto encoder,
                            SmallStringSetElementEncoder::From(&data));

  std::string encoded_str;
  ABSL_ASSERT_OK(encoder.Encode("hello", encoded_str));
  ABSL_ASSERT_OK(encoder.Encode("world", encoded_str));

  flatbuffers::FlatBufferBuilder fbb;
  const flatbuffers::Offset<SmallStringVectorFb> data_fb_offset =
      data.ToFlatBuffer(fbb);
  SmallStringVectorUint8ElementDecoder decoder{
      flatbuffers::GetTemporaryPointer(fbb, data_fb_offset)};

  absl::string_view encoded = encoded_str;
  EXPECT_EQ(decoder.Decode(encoded), "hello");
  EXPECT_EQ(decoder.Decode(encoded), "world");
  EXPECT_THAT(encoded, IsEmpty());

  EXPECT_THAT(encoder.Encode("unknown", encoded_str), Not(IsOk()));
}

TEST(SmallStringSetElementEncoderTest, TooManyElements) {
  SmallStringSetBuilder builder;
  for (int i = 0; i < 256; ++i) {
    builder.Add(std::string(1, static_cast<char>(i)));
  }
  builder.Add(absl::string_view{"extra"});
  ABSL_ASSERT_OK_AND_ASSIGN(const SmallStringSetData data,
                            std::move(builder).Build());
  EXPECT_THAT(SmallStringSetElementEncoder::From(&data).status(), Not(IsOk()));
}

}  // namespace
}  // namespace subako_nlp::hamlex
