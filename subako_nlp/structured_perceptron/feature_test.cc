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

#include "subako_nlp/structured_perceptron/feature.h"

#include <cstddef>
#include <random>
#include <string>

#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace subako_nlp {

TEST(FeatureVectorTest, SerializeTest) {
  IndexedFloatFeatureVector fvec;

  EXPECT_EQ(fvec.ToString(), "");
  EXPECT_TRUE(fvec.ParseFromString(""));
  EXPECT_EQ(fvec.ToString(), "");

  EXPECT_TRUE(fvec.ParseFromString("0:1 1:1 2:1"));
  EXPECT_FALSE(fvec.ParseFromString("0:1 -1:1 2:1"));
  EXPECT_FALSE(fvec.ParseFromString("0:1 1 2"));

  std::mt19937 rnd;
  std::uniform_int_distribution<int> dist(1, 1000);

  for (int n = 0; n < 100; ++n) {
    const std::size_t size = static_cast<std::size_t>(dist(rnd));
    std::string line;
    for (std::size_t i = 0; i < size; ++i) {
      if (i > 0) line += ' ';
      absl::StrAppend(&line, dist(rnd), ":", dist(rnd) % 3 + 1);
    }
    EXPECT_TRUE(fvec.ParseFromString(line));
    EXPECT_EQ(line, fvec.ToString());
  }
}

TEST(FeatureVectorTest, OperatorTest) {
  IndexedFloatFeatureVector fvec;

  fvec.ParseFromString("0:1 1:1 2:1");
  fvec *= 2.0;
  EXPECT_EQ(fvec.ToString(), "0:2 1:2 2:2");
  fvec /= 2.0;
  EXPECT_EQ(fvec.ToString(), "0:1 1:1 2:1");
  fvec += 3.0;
  EXPECT_EQ(fvec.ToString(), "0:4 1:4 2:4");
  fvec -= 2.0;
  EXPECT_EQ(fvec.ToString(), "0:2 1:2 2:2");
  fvec = -fvec;
  EXPECT_EQ(fvec.ToString(), "0:-2 1:-2 2:-2");
  fvec = -fvec / 2;
  EXPECT_EQ(fvec.ToString(), "0:1 1:1 2:1");

  IndexedFloatFeatureVector fvec2;
  fvec2 = fvec * 2;
  EXPECT_EQ(fvec2.ToString(), "0:2 1:2 2:2");
  fvec2 = fvec / 2;
  EXPECT_EQ(fvec2.ToString(), "0:0.5 1:0.5 2:0.5");
  fvec2 = fvec + 3;
  EXPECT_EQ(fvec2.ToString(), "0:4 1:4 2:4");
  fvec2 = fvec - 2;
  EXPECT_EQ(fvec2.ToString(), "0:-1 1:-1 2:-1");
}

TEST(FeatureVectorTest, AddTest) {
  IndexedFloatFeatureVector fvec1;
  IndexedFloatFeatureVector fvec2;

  EXPECT_TRUE(fvec1.ParseFromString("0:1 1:2 2:3"));
  EXPECT_TRUE(fvec2.ParseFromString("0:1 1:2 2:3"));

  fvec1 += fvec2;
  EXPECT_EQ(fvec1.ToString(), "0:1 1:2 2:3 0:1 1:2 2:3");

  fvec1 -= fvec2;
  EXPECT_EQ(fvec1.ToString(),
            "0:1 1:2 2:3 0:1 1:2 2:3 "
            "0:-1 1:-2 2:-3");
}

TEST(FeatureVectorTest, SortTest) {
  IndexedFloatFeatureVector fvec;
  EXPECT_TRUE(fvec.ParseFromString("2:3 0:1 1:2"));
  fvec.Sort();
  EXPECT_EQ(fvec.ToString(), "0:1 1:2 2:3");
}

TEST(FeatureVectorTest, SortTest2) {
  IndexedFloatFeatureVector fvec;
  EXPECT_TRUE(fvec.ParseFromString("0:1 1:2 2:3 0:1 1:2 2:3"));
  fvec.Sort();
  EXPECT_EQ(fvec.ToString(), "0:1 0:1 1:2 1:2 2:3 2:3");
}

TEST(FeatureVectorTest, AddAndCompressTest) {
  IndexedFloatFeatureVector fvec1;
  IndexedFloatFeatureVector fvec2;

  EXPECT_TRUE(fvec1.ParseFromString("0:1 1:2 2:3"));
  EXPECT_TRUE(fvec2.ParseFromString("0:1 1:2 2:3"));

  IndexedFloatFeatureVector fvec3 = fvec1 + fvec2;
  fvec3.Compress();
  EXPECT_EQ(fvec3.ToString(), "0:2 1:4 2:6");

  IndexedFloatFeatureVector fvec4 = fvec1 - fvec2;
  fvec4.Compress();
  EXPECT_EQ(fvec4.ToString(), "");

  IndexedFloatFeatureVector fvec5 = fvec3 - fvec2;
  fvec5.Compress();
  EXPECT_EQ(fvec5.ToString(), "0:1 1:2 2:3");
}

TEST(FeatureVectorTest, DotTest) {
  IndexedFloatFeatureVector fvec;

  fvec.ParseFromString("0:1 1:4 2:5");
  EXPECT_EQ(42, fvec * fvec);

  IndexedFloatFeatureVector fvec2;
  fvec2.ParseFromString("0:1 1:1 2:1");
  EXPECT_EQ(10, fvec * fvec2);

  fvec2.ParseFromString("10:1 11:1 12:1");
  EXPECT_EQ(0, fvec * fvec2);

  fvec2.ParseFromString("10:1 1:1 2:2");
  EXPECT_EQ(14, fvec * fvec2);
}

TEST(WeightTest, SerializeTest) {
  FloatFeatureWeightVector wvec;

  EXPECT_EQ(wvec.ToString(), "");
  EXPECT_TRUE(wvec.ParseFromString(""));
  EXPECT_EQ(wvec.ToString(), "");
  EXPECT_TRUE(wvec.ParseFromString("1 1 1"));

  std::mt19937 rnd;
  std::uniform_int_distribution<int> dist(1, 1000);

  for (int n = 0; n < 100; ++n) {
    const std::size_t size = static_cast<std::size_t>(dist(rnd));
    std::string line;
    for (std::size_t i = 0; i < size; ++i) {
      if (i > 0) line += ' ';
      absl::StrAppend(&line, dist(rnd) % 3 + 1);
    }
    EXPECT_TRUE(wvec.ParseFromString(line));
    EXPECT_EQ(line, wvec.ToString());
  }
}

TEST(WeightTest, OperatorTest) {
  FloatFeatureWeightVector wvec;

  wvec.ParseFromString("1 2 3");
  wvec *= 2.0;
  EXPECT_EQ(wvec.ToString(), "2 4 6");

  wvec /= 2.0;
  EXPECT_EQ(wvec.ToString(), "1 2 3");
  wvec += 3.0;
  EXPECT_EQ(wvec.ToString(), "4 5 6");
  wvec -= 2.0;
  EXPECT_EQ(wvec.ToString(), "2 3 4");
  wvec = -wvec;
  EXPECT_EQ(wvec.ToString(), "-2 -3 -4");

  IndexedFloatFeatureVector fvec;
  fvec.ParseFromString("0:4 1:5 2:6");
  wvec.ParseFromString("0 1 2");
  wvec += fvec;
  EXPECT_EQ(wvec.ToString(), "4 6 8");

  EXPECT_TRUE(fvec.ParseFromString("3:1"));
  wvec += fvec;
  EXPECT_EQ(wvec.ToString(), "4 6 8 1");

  EXPECT_TRUE(fvec.ParseFromString("1:5 2:3"));
  wvec -= fvec;
  EXPECT_EQ(wvec.ToString(), "4 1 5 1");
}

TEST(WeightTest, NonZeroTest) {
  FloatFeatureWeightVector wvec;

  wvec.ParseFromString("1 2 3");
  EXPECT_EQ(3, wvec.non_zero_size());

  wvec.ParseFromString("1 2 0");
  EXPECT_EQ(2, wvec.non_zero_size());

  wvec.ParseFromString("0 0 0");
  EXPECT_EQ(0, wvec.non_zero_size());
}

TEST(WeightTest, DotTest) {
  FloatFeatureWeightVector wvec;

  IndexedFloatFeatureVector fvec;
  fvec.ParseFromString("0:4 1:5 2:6");
  wvec.ParseFromString("1 2 3");
  EXPECT_NEAR(32, wvec * fvec, 0.001);
  EXPECT_NEAR(32, fvec * wvec, 0.001);
  EXPECT_NEAR(32, &wvec[0] * fvec, 0.001);
  EXPECT_NEAR(32, fvec * &wvec[0], 0.001);

  fvec.ParseFromString("0:4");
  wvec.ParseFromString("1 2 3");
  EXPECT_NEAR(4, wvec * fvec, 0.001);
  EXPECT_NEAR(4, fvec * wvec, 0.001);
  EXPECT_NEAR(4, &wvec[0] * fvec, 0.001);
  EXPECT_NEAR(4, fvec * &wvec[0], 0.001);
}
}  // namespace subako_nlp
