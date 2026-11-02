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

#include "subako_nlp/mallocator/mallocator.h"

#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"

namespace subako_nlp {
namespace {

using ::absl_testing::IsOk;
using ::testing::Not;

struct TestObj {
  __int128 val = 0;

  void Clear() { val = 0; }
};

using TestAllocator =
    MAllocator<mallocator::AllocT<TestObj, 1>, mallocator::AllocT<char, 128>>;

TEST(MAllocatorTest, AllocateTest) {
  TestAllocator allocator;
  EXPECT_EQ(TestAllocator::REUSE, allocator.mode());

  ABSL_ASSERT_OK_AND_ASSIGN(char* buf, allocator.New<char>(8));
  buf[7] = 'a';

  ABSL_ASSERT_OK_AND_ASSIGN(auto str, allocator.AllocateString("test"));
  EXPECT_EQ("test", str);

  unsigned int seedp = 0;
  for (int n = 0; n < 100; ++n) {
    auto input = absl::StrCat(rand_r(&seedp));
    ABSL_ASSERT_OK_AND_ASSIGN(auto output, allocator.AllocateString(input));
    EXPECT_EQ(input, output);
  }
}

TEST(MAllocatorTest, AllocateStringTest) {
  MAllocator<mallocator::AllocT<char, 8>> allocator;
  ABSL_EXPECT_OK(allocator.AllocateString("12345678"));
  EXPECT_THAT(allocator.AllocateString("123456789"), Not(IsOk()));
}

TEST(MAllocatorTest, ReuseTest) {
  TestAllocator allocator;
  EXPECT_EQ(TestAllocator::REUSE, allocator.mode());
  EXPECT_EQ(allocator.MAllocatorOf<TestObj>::size(), 0);
  EXPECT_EQ(allocator.MAllocatorOf<TestObj>::capacity(), 0);
  TestObj* o1 = allocator.New<TestObj>();
  EXPECT_EQ(allocator.MAllocatorOf<TestObj>::size(), 1);
  EXPECT_EQ(allocator.MAllocatorOf<TestObj>::capacity(), 1);
  EXPECT_EQ(o1->val, 0);
  o1->val = 5;
  allocator.Clear();
  EXPECT_EQ(allocator.MAllocatorOf<TestObj>::size(), 0);
  EXPECT_EQ(allocator.MAllocatorOf<TestObj>::capacity(), 1);

  TestObj* o2 = allocator.New<TestObj>();
  EXPECT_EQ(allocator.MAllocatorOf<TestObj>::size(), 1);
  EXPECT_EQ(allocator.MAllocatorOf<TestObj>::capacity(), 1);
  EXPECT_EQ(o1, o2);
  EXPECT_EQ(o1->val, 0);
}

TEST(MAllocatorTest, NeverDeleteTest) {
  TestAllocator allocator(TestAllocator::NEVER_DELETE);
  EXPECT_EQ(TestAllocator::NEVER_DELETE, allocator.mode());
  EXPECT_EQ(allocator.MAllocatorOf<TestObj>::size(), 0);
  EXPECT_EQ(allocator.MAllocatorOf<TestObj>::capacity(), 0);
  TestObj* o1 = allocator.New<TestObj>();
  EXPECT_EQ(allocator.MAllocatorOf<TestObj>::size(), 1);
  EXPECT_EQ(allocator.MAllocatorOf<TestObj>::capacity(), 1);
  allocator.Clear();
  EXPECT_EQ(allocator.MAllocatorOf<TestObj>::size(), 1);
  EXPECT_EQ(allocator.MAllocatorOf<TestObj>::capacity(), 1);

  TestObj* o2 = allocator.New<TestObj>();
  EXPECT_EQ(allocator.MAllocatorOf<TestObj>::size(), 2);
  EXPECT_EQ(allocator.MAllocatorOf<TestObj>::capacity(), 2);
  EXPECT_NE(o1, o2);
}

TEST(MAllocatorTest, AlwaysDeleteTest) {
  TestAllocator allocator(TestAllocator::ALWAYS_DELETE);
  EXPECT_EQ(TestAllocator::ALWAYS_DELETE, allocator.mode());
  EXPECT_EQ(allocator.MAllocatorOf<TestObj>::size(), 0);
  EXPECT_EQ(allocator.MAllocatorOf<TestObj>::capacity(), 0);
  TestObj* o1 = allocator.New<TestObj>();
  EXPECT_EQ(allocator.MAllocatorOf<TestObj>::size(), 1);
  EXPECT_EQ(allocator.MAllocatorOf<TestObj>::capacity(), 1);
  allocator.Clear();
  EXPECT_EQ(allocator.MAllocatorOf<TestObj>::size(), 0);
  EXPECT_EQ(allocator.MAllocatorOf<TestObj>::capacity(), 0);

  TestObj* o2 = allocator.New<TestObj>();
  EXPECT_EQ(allocator.MAllocatorOf<TestObj>::size(), 1);
  EXPECT_EQ(allocator.MAllocatorOf<TestObj>::capacity(), 1);
  EXPECT_NE(o1, o2);
}

}  // namespace
}  // namespace subako_nlp
