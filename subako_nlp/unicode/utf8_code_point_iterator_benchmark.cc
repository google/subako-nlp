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

#include <cstdint>

#include "absl/strings/string_view.h"
#include "benchmark/benchmark.h"
#include "subako_nlp/unicode/utf8_code_point_iterator.h"

namespace subako_nlp {
namespace {

constexpr absl::string_view kAsciiText =
    "The quick brown fox jumps over the lazy dog. "
    "Pack my box with five dozen liquor jugs.";

constexpr absl::string_view kCjkText =
    "日本語のテキストです。これはテストです。全角文字のテストを行います。"
    "音声合成システムのためのユニコード文字列処理のベンチマーク。";

constexpr absl::string_view kMixedText =
    "Hello World! こんにちは世界！ Съешь ещё чаю. 🌍🚀 "
    "Testing 123, 456, 789. End of string.";

void BM_UnsafeForward_Ascii(benchmark::State& state) {
  for (auto _ : state) {
    auto it = UnsafeUtf8CodePointIterator::Begin(kAsciiText);
    auto end = UnsafeUtf8CodePointIterator::End(kAsciiText);
    while (it != end) {
      char32_t cp = *it;
      benchmark::DoNotOptimize(cp);
      ++it;
    }
  }
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          kAsciiText.size());
}

void BM_UnsafeBackward_Ascii(benchmark::State& state) {
  for (auto _ : state) {
    auto it = UnsafeUtf8CodePointIterator::End(kAsciiText);
    auto begin = UnsafeUtf8CodePointIterator::Begin(kAsciiText);
    while (it != begin) {
      --it;
      char32_t cp = *it;
      benchmark::DoNotOptimize(cp);
    }
  }
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          kAsciiText.size());
}

void BM_SafeForward_Ascii(benchmark::State& state) {
  for (auto _ : state) {
    auto it = Utf8CodePointIterator::Begin(kAsciiText);
    auto end = Utf8CodePointIterator::End(kAsciiText);
    while (it != end) {
      auto cp = *it;
      benchmark::DoNotOptimize(cp);
      ++it;
    }
  }
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          kAsciiText.size());
}

void BM_SafeBackward_Ascii(benchmark::State& state) {
  for (auto _ : state) {
    auto it = Utf8CodePointIterator::End(kAsciiText);
    auto begin = Utf8CodePointIterator::Begin(kAsciiText);
    while (it != begin) {
      --it;
      auto cp = *it;
      benchmark::DoNotOptimize(cp);
    }
  }
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          kAsciiText.size());
}

// CJK (3-byte UTF-8)
void BM_UnsafeForward_Cjk(benchmark::State& state) {
  for (auto _ : state) {
    auto it = UnsafeUtf8CodePointIterator::Begin(kCjkText);
    auto end = UnsafeUtf8CodePointIterator::End(kCjkText);
    while (it != end) {
      char32_t cp = *it;
      benchmark::DoNotOptimize(cp);
      ++it;
    }
  }
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          kCjkText.size());
}

void BM_UnsafeBackward_Cjk(benchmark::State& state) {
  for (auto _ : state) {
    auto it = UnsafeUtf8CodePointIterator::End(kCjkText);
    auto begin = UnsafeUtf8CodePointIterator::Begin(kCjkText);
    while (it != begin) {
      --it;
      char32_t cp = *it;
      benchmark::DoNotOptimize(cp);
    }
  }
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          kCjkText.size());
}

void BM_SafeForward_Cjk(benchmark::State& state) {
  for (auto _ : state) {
    auto it = Utf8CodePointIterator::Begin(kCjkText);
    auto end = Utf8CodePointIterator::End(kCjkText);
    while (it != end) {
      auto cp = *it;
      benchmark::DoNotOptimize(cp);
      ++it;
    }
  }
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          kCjkText.size());
}

void BM_SafeBackward_Cjk(benchmark::State& state) {
  for (auto _ : state) {
    auto it = Utf8CodePointIterator::End(kCjkText);
    auto begin = Utf8CodePointIterator::Begin(kCjkText);
    while (it != begin) {
      --it;
      auto cp = *it;
      benchmark::DoNotOptimize(cp);
    }
  }
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          kCjkText.size());
}

// Mixed text
void BM_UnsafeForward_Mixed(benchmark::State& state) {
  for (auto _ : state) {
    for (char32_t cp : UnsafeUtf8CodePoints(kMixedText)) {
      benchmark::DoNotOptimize(cp);
    }
  }
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          kMixedText.size());
}

void BM_SafeForward_Mixed(benchmark::State& state) {
  for (auto _ : state) {
    for (const auto& cp : Utf8CodePoints(kMixedText)) {
      benchmark::DoNotOptimize(cp);
    }
  }
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          kMixedText.size());
}

BENCHMARK(BM_UnsafeForward_Ascii);
BENCHMARK(BM_UnsafeBackward_Ascii);
BENCHMARK(BM_SafeForward_Ascii);
BENCHMARK(BM_SafeBackward_Ascii);

BENCHMARK(BM_UnsafeForward_Cjk);
BENCHMARK(BM_UnsafeBackward_Cjk);
BENCHMARK(BM_SafeForward_Cjk);
BENCHMARK(BM_SafeBackward_Cjk);

BENCHMARK(BM_UnsafeForward_Mixed);
BENCHMARK(BM_SafeForward_Mixed);

}  // namespace
}  // namespace subako_nlp
