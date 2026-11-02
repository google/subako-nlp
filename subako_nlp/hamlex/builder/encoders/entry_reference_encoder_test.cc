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

#include "subako_nlp/hamlex/builder/encoders/entry_reference_encoder.h"

#include <string>

#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/hamlex/decoders/entry_reference_decoder.h"

namespace subako_nlp::hamlex {
namespace {

using ::testing::FieldsAre;
using ::testing::IsEmpty;

TEST(EntryReferenceEncoderTest, BasicTest) {
  std::string data_str;
  ABSL_ASSERT_OK(EntryReferenceEncoder{}.Encode({12, 24}, data_str));

  absl::string_view data = data_str;
  EXPECT_THAT(EntryReferenceDecoder{}.Decode(data), FieldsAre(12, 24));
  EXPECT_THAT(data, IsEmpty());
}

}  // namespace
}  // namespace subako_nlp::hamlex
