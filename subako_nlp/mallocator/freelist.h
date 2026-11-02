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

#ifndef SUBAKO_NLP_MALLOCATOR_FREELIST_H_
#define SUBAKO_NLP_MALLOCATOR_FREELIST_H_

#include <cstddef>
#include <vector>

#include "gloop/util/gtl/unique_array.h"

namespace subako_nlp::mallocator {

// Allocates objects of type `T` in chunks of the given `chunk_size`.
template <class T>
class FreeList {
 public:
  explicit FreeList(std::size_t chunk_size) : chunk_size_(chunk_size) {}

  // Moveable but not copyable.
  FreeList(FreeList&&) noexcept = default;

  FreeList& operator=(FreeList&& other) noexcept {
    freelist_ = std::move(other.freelist_);
    element_index_ = other.element_index_;
    chunk_index_ = other.chunk_index_;
    chunk_size_ = other.chunk_size_;
    return *this;
  }

  FreeList(const FreeList&) = delete;
  FreeList& operator=(const FreeList&) = delete;

  void Clear() {
    chunk_index_ = 0;
    element_index_ = 0;
  }

  // Returns the number of allocated elements in-use.
  std::size_t size() const {
    return chunk_size_ * chunk_index_ + element_index_;
  }

  // Returns the total number of elements that this allocator can hold without
  // growing.
  std::size_t capacity() const { return chunk_size_ * freelist_.size(); }

  // Returns the element as an array.
  T* operator[](int index) const {
    return freelist_[index / chunk_size_].data() + index % chunk_size_;
  }

  T* Allocate(std::size_t size = 1) {
    if ((element_index_ + size - 1) >= chunk_size_) {
      ++chunk_index_;
      element_index_ = 0;
    }

    if (chunk_index_ == freelist_.size()) {
      auto chunk = gtl::MakeUniqueArrayForOverwrite<T>(chunk_size_);
      freelist_.push_back(std::move(chunk));
    }

    T* result = freelist_[chunk_index_].data() + element_index_;
    element_index_ += size;

    return result;
  }

  std::size_t chunk_size() const { return chunk_size_; }

 private:
  std::vector<gtl::UniqueArray<T>> freelist_;
  std::size_t element_index_ = 0;
  std::size_t chunk_index_ = 0;
  std::size_t chunk_size_ = 0;
};

}  // namespace subako_nlp::mallocator
#endif  // SUBAKO_NLP_MALLOCATOR_FREELIST_H_
