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

#ifndef SUBAKO_NLP_HAMLEX_BUILDER_ALIGNED_DATA_H_
#define SUBAKO_NLP_HAMLEX_BUILDER_ALIGNED_DATA_H_

#include <cstddef>
#include <cstring>
#include <new>

#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "gloop/util/gtl/unique_array.h"

namespace subako_nlp::hamlex {

template <std::align_val_t Alignment>
class AlignedData {
  struct Deleter {
    void operator()(std::uint8_t* ptr) const {
      ::operator delete[](ptr, Alignment);
    }
  };

 public:
  explicit AlignedData(absl::string_view str)
      : data_(new (Alignment) std::uint8_t[str.size()], str.size()),
        size_(str.size()) {
    std::memcpy(data_.data(), str.data(), str.size());
  }

  absl::Span<const std::uint8_t> data() const {
    return absl::MakeConstSpan(data_.data(), size_);
  }

 private:
  gtl::UniqueArray<std::uint8_t, Deleter> data_;
  std::size_t size_;
};

}  // namespace subako_nlp::hamlex

#endif  // SUBAKO_NLP_HAMLEX_BUILDER_ALIGNED_DATA_H_
