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

#include <cstddef>

#include "absl/strings/string_view.h"
#include "benchmark/benchmark.h"
#include "subako_nlp/unicode/utf8_decode.h"

namespace subako_nlp {
namespace {
constexpr absl::string_view kSingleCodePointInputs[]{
    "a",   // 1
    "b",   // 1
    "c",   // 1
    "ф",   // 2
    "ы",   // 2
    "л",   // 2
    "あ",  // 3
    "か",  // 3
    "さ",  // 3
    "🐱",  // 4
    "🐕",  // 4
    "🐰",  // 4
};
}  // namespace

void BM_FirstUtf8CodePointLen(benchmark::State& state) {
  for (auto _ : state) {
    for (const absl::string_view input : kSingleCodePointInputs) {
      size_t len = FirstUtf8CodePointLen(input);
      benchmark::DoNotOptimize(len);
    }
  }
}

void BM_DecodeUtf8(benchmark::State& state) {
  for (auto _ : state) {
    for (const absl::string_view input : kSingleCodePointInputs) {
      size_t len;
      char32_t cp = DecodeUtf8(input, &len);
      benchmark::DoNotOptimize(cp);
      benchmark::DoNotOptimize(len);
    }
  }
}

void BM_UnsafeFirstUtf8CodePointSlice(benchmark::State& state) {
  for (auto _ : state) {
    for (const absl::string_view input : kSingleCodePointInputs) {
      absl::string_view cp = UnsafeFirstUtf8CodePointSlice(input);
      benchmark::DoNotOptimize(cp);
    }
  }
}

void BM_UnsafeFirstUtf8CodePoint(benchmark::State& state) {
  for (auto _ : state) {
    for (const absl::string_view input : kSingleCodePointInputs) {
      char32_t cp = UnsafeFirstUtf8CodePoint(input);
      benchmark::DoNotOptimize(cp);
    }
  }
}

void BM_DecodeLastUtf8(benchmark::State& state) {
  for (auto _ : state) {
    for (const absl::string_view input : kSingleCodePointInputs) {
      size_t len;
      char32_t cp = DecodeLastUtf8(input, &len);
      benchmark::DoNotOptimize(cp);
      benchmark::DoNotOptimize(len);
    }
  }
}

void BM_UnsafeLastUtf8CodePointSlice(benchmark::State& state) {
  for (auto _ : state) {
    for (const absl::string_view input : kSingleCodePointInputs) {
      absl::string_view cp = UnsafeLastUtf8CodePointSlice(input);
      benchmark::DoNotOptimize(cp);
    }
  }
}

void BM_UnsafeLastUtf8CodePoint(benchmark::State& state) {
  for (auto _ : state) {
    for (const absl::string_view input : kSingleCodePointInputs) {
      char32_t cp = UnsafeLastUtf8CodePoint(input);
      benchmark::DoNotOptimize(cp);
    }
  }
}

BENCHMARK(BM_FirstUtf8CodePointLen);
BENCHMARK(BM_DecodeUtf8);
BENCHMARK(BM_UnsafeFirstUtf8CodePointSlice);
BENCHMARK(BM_UnsafeFirstUtf8CodePoint);
BENCHMARK(BM_DecodeLastUtf8);
BENCHMARK(BM_UnsafeLastUtf8CodePointSlice);
BENCHMARK(BM_UnsafeLastUtf8CodePoint);

}  // namespace subako_nlp
