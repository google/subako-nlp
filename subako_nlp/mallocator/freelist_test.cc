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

#include "subako_nlp/mallocator/freelist.h"

#include "absl/status/status_matchers.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace subako_nlp::mallocator {
namespace {

TEST(FreeListTest, BasicTest) {
  FreeList<int> l(5);
  EXPECT_EQ(0, l.size());

  constexpr int kSize = 32;

  for (int i = 0; i < kSize; ++i) {
    int* n = l.Allocate();
    *n = i;
  }

  EXPECT_EQ(kSize, l.size());
  for (int i = 0; i < kSize; ++i) {
    EXPECT_EQ(i, *l[i]);
  }

  l.Clear();
  EXPECT_EQ(0, l.size());
}

}  // namespace
}  // namespace subako_nlp::mallocator
