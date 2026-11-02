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

#ifndef SUBAKO_NLP_MALLOCATOR_MALLOCATOR_H_
#define SUBAKO_NLP_MALLOCATOR_MALLOCATOR_H_

#include <cstddef>
#include <cstring>
#include <type_traits>

#include "absl/base/optimization.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "gloop/util/status/ret_check.h"
#include "subako_nlp/mallocator/freelist.h"

namespace subako_nlp {

// Controls the behaviour of the `Clear` method.
class MAllocatorMode {
 public:
  // We use this instead of an enum class so that it can be referred to via a
  // particular Allocator type (e.g. MyAllocator::REUSE).
  enum Mode {
    REUSE = 0,          // Reuse the allocations. (default)
    ALWAYS_DELETE = 1,  // Always delete the allocations.
    NEVER_DELETE = 2    // Never delete the allocations until destructor.
  };

  explicit MAllocatorMode(MAllocatorMode::Mode mode = REUSE) : mode_(mode) {}

  MAllocatorMode::Mode mode() const { return mode_; }

 protected:
  Mode mode_;
};

namespace mallocator_internal {

template <typename T>
concept HasClearLowercase =
    std::is_invocable_r_v<void, decltype(&T::clear), T*>;

template <typename T>
concept HasClearCapitalized =
    std::is_invocable_r_v<void, decltype(&T::Clear), T*>;

// Initialize a result. Calls `clear` or `Clear` for classes.
// No-op for primitive types.
template <HasClearLowercase T>
void init(T* x) {
  x->clear();
}

template <HasClearCapitalized T>
void init(T* x) {
  x->Clear();
}

template <typename T>
  requires std::is_fundamental_v<T>
void init(T* x) {}

}  // namespace mallocator_internal

// Allocator of type T.
template <typename T>
class MAllocatorOf : public virtual MAllocatorMode {
 public:
  explicit MAllocatorOf(std::size_t chunk_size,
                        MAllocatorMode::Mode mode = MAllocatorMode::REUSE)
      : MAllocatorMode(mode), free_list_(chunk_size) {}

  template <typename U, typename = std::enable_if_t<std::is_same_v<T, U>>>
  U* New() {
    U* result = free_list_.Allocate();
    mallocator_internal::init(result);
    return result;
  }

  // Allocates `n` objects.
  // Returns an error if `n == 0` or `n > chunk_size`.
  template <typename U, typename = std::enable_if_t<std::is_same_v<T, U>>>
  absl::StatusOr<U*> New(std::size_t n) {
    RET_CHECK_GT(n, 0);
    RET_CHECK_LE(n, free_list_.chunk_size());
    U* result = free_list_.Allocate(n);
    for (std::size_t i = 0; i < n; ++i) mallocator_internal::init(result + i);
    return result;
  }

  // Allocates a new string with content from `str`.
  // Returns an error if `str.size() > chunk_size`.
  template <typename T1 = T,
            typename = std::enable_if_t<std::is_same_v<T1, char>>>
  absl::StatusOr<absl::string_view> AllocateString(absl::string_view str) {
    RET_CHECK_LE(str.size(), free_list_.chunk_size());
    if (ABSL_PREDICT_FALSE(str.empty())) return "";
    char* result = free_list_.Allocate(str.size());
    std::memcpy(result, str.data(), str.size());
    return absl::string_view(result, str.size());
  }

  void Clear() {
    if (mode_ == MAllocatorMode::REUSE) {
      free_list_.Clear();
    } else if (mode_ == MAllocatorMode::ALWAYS_DELETE) {
      free_list_ =
          ::subako_nlp::mallocator::FreeList<T>(free_list_.chunk_size());
    } else if (mode_ == MAllocatorMode::NEVER_DELETE) {
      // Do nothing.
    }
  }

  // Returns the number of allocated elements.
  std::size_t size() const { return free_list_.size(); }

  // Returns the total number of elements that this allocator can hold without
  // growing.
  std::size_t capacity() const { return free_list_.capacity(); }

 private:
  ::subako_nlp::mallocator::FreeList<T> free_list_;
};

namespace mallocator {

// An allocator of object of type T in chunks of size N.
template <typename T, std::size_t N>
class AllocT : public virtual MAllocatorMode, public MAllocatorOf<T> {
 public:
  explicit AllocT(MAllocatorMode::Mode mode = MAllocatorMode::REUSE)
      : MAllocatorMode(mode), MAllocatorOf<T>(N, mode) {}
};

}  // namespace mallocator

// An allocator that can allocate types from the given `AllocT` or
// `MAllocator` type parameters.
//
// To allocate an object of type T:
//
//   T *x = allocator.New<T>();
//
// To allocate n objects of type T:
//
//   T *x = allocator.New<T>(n);
//
// If `T` is char, there is an additional convenience method for allocating
// and copying from a string_view:
//
//   absl::string_view x = allocator.AllocateString("Hello");
//
// If `T` is a class or a struct, `clear()` or `Clear()` is called after the
// allocation (the type may be re-used).
//
// If `T` is a primitive type, it is returned uninitialized.
template <typename... Ts>
class MAllocator : public virtual MAllocatorMode, public Ts... {
 public:
  explicit MAllocator(MAllocatorMode::Mode mode = MAllocatorMode::REUSE)
      : MAllocatorMode(mode), Ts(mode)... {}

  // Allow these methods to participate in overload resolution across Ts.
  using Ts::New...;
  using Ts::AllocateString...;

  void Clear() { (Ts::Clear(), ...); }
};

}  // namespace subako_nlp
#endif  // SUBAKO_NLP_MALLOCATOR_MALLOCATOR_H_
