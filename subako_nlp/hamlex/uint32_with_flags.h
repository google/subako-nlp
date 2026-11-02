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

#ifndef SUBAKO_NLP_HAMLEX_UINT32_WITH_FLAGS_H_
#define SUBAKO_NLP_HAMLEX_UINT32_WITH_FLAGS_H_

#include <bitset>
#include <cstddef>
#include <cstdint>

namespace subako_nlp::hamlex {
template <size_t N>
struct UInt32WithFlags {
  static_assert(N <= 31, "No more than 31 flags allowed.");
  std::uint32_t value;
  std::bitset<N> flags;
};

}  // namespace subako_nlp::hamlex

#endif  // SUBAKO_NLP_HAMLEX_UINT32_WITH_FLAGS_H_
