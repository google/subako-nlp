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

#include "subako_nlp/hamlex/marisa_trie_map.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <new>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "marisa/base.h"
#include "marisa/trie.h"

namespace subako_nlp::hamlex {
namespace {

constexpr char kMarisaHeader[16] = "We love Marisa.";
constexpr std::size_t kUnitBytes = MARISA_WORD_SIZE / 8;
constexpr std::size_t kRankIndexBytes = 3 * sizeof(std::uint32_t);
constexpr std::size_t kCacheEntryBytes = 3 * sizeof(std::uint32_t);

struct BitVectorInfo {
  std::uint64_t units_bytes = 0;
  std::uint32_t size = 0;
  std::uint32_t num_1s = 0;
  std::size_t ranks_count = 0;
  std::size_t select0s_count = 0;
  std::size_t select1s_count = 0;
};

class MarisaCursor {
 public:
  explicit MarisaCursor(absl::Span<const std::uint8_t> data)
      : ptr_(data.data()), remaining_(data.size()) {}

  template <typename T>
  absl::Status ReadPod(T& out) {
    if (remaining_ < sizeof(T)) {
      return absl::InvalidArgumentError("Marisa trie data is truncated");
    }
    std::memcpy(&out, ptr_, sizeof(T));
    ptr_ += sizeof(T);
    remaining_ -= sizeof(T);
    return absl::OkStatus();
  }

  absl::Status SkipBytes(std::size_t n) {
    if (remaining_ < n) {
      return absl::InvalidArgumentError("Marisa trie data is truncated");
    }
    ptr_ += n;
    remaining_ -= n;
    return absl::OkStatus();
  }

  absl::Status SkipVector(std::size_t elem_size, std::size_t& out_count,
                          std::uint64_t& out_bytes) {
    std::uint64_t total_size = 0;
    if (absl::Status s = ReadPod(total_size); !s.ok()) return s;
    if (total_size > std::numeric_limits<std::size_t>::max() ||
        (total_size % elem_size) != 0) {
      return absl::InvalidArgumentError("Marisa trie vector size is invalid");
    }
    const std::size_t byte_size = static_cast<std::size_t>(total_size);
    const std::size_t pad = (8 - (byte_size % 8)) % 8;
    if (byte_size > remaining_ || pad > remaining_ - byte_size) {
      return absl::InvalidArgumentError("Marisa trie vector is truncated");
    }
    ptr_ += byte_size + pad;
    remaining_ -= byte_size + pad;
    out_bytes = total_size;
    out_count = byte_size / elem_size;
    return absl::OkStatus();
  }

  absl::Status SkipBitVector(BitVectorInfo& out) {
    std::size_t unused_count = 0;
    std::uint64_t unused_bytes = 0;
    if (absl::Status s = SkipVector(kUnitBytes, unused_count, out.units_bytes);
        !s.ok()) {
      return s;
    }
    if (absl::Status s = ReadPod(out.size); !s.ok()) return s;
    if (absl::Status s = ReadPod(out.num_1s); !s.ok()) return s;
    if (out.num_1s > out.size) {
      return absl::InvalidArgumentError(
          "Marisa trie bitvector num_1s exceeds size");
    }
    if (out.size > 0) {
      // `BitVector::push_back` grows `units_` in 64-bit (8-byte) chunks, and
      // 32-bit `select0`/`select1` read pairs of 32-bit units.
      const std::uint64_t required_bytes =
          (((std::uint64_t{out.size} - 1) / 64) + 1) * 8;
      if (out.units_bytes < required_bytes) {
        return absl::InvalidArgumentError(
            "Marisa trie bitvector units buffer is smaller than bit size");
      }
    }
    if (absl::Status s =
            SkipVector(kRankIndexBytes, out.ranks_count, unused_bytes);
        !s.ok()) {
      return s;
    }
    if (absl::Status s =
            SkipVector(sizeof(std::uint32_t), out.select0s_count, unused_bytes);
        !s.ok()) {
      return s;
    }
    if (absl::Status s =
            SkipVector(sizeof(std::uint32_t), out.select1s_count, unused_bytes);
        !s.ok()) {
      return s;
    }
    return absl::OkStatus();
  }

  absl::Status SkipFlatVector(std::uint64_t& out_size) {
    std::size_t unused_count = 0;
    std::uint64_t units_bytes = 0;
    if (absl::Status s = SkipVector(kUnitBytes, unused_count, units_bytes);
        !s.ok()) {
      return s;
    }
    std::uint32_t value_size = 0;
    std::uint32_t mask = 0;
    std::uint64_t size = 0;
    if (absl::Status s = ReadPod(value_size); !s.ok()) return s;
    if (value_size > 32) {
      return absl::InvalidArgumentError(
          "Marisa trie flat vector value_size exceeds 32");
    }
    if (absl::Status s = ReadPod(mask); !s.ok()) return s;
    if (absl::Status s = ReadPod(size); !s.ok()) return s;
    if (size > std::numeric_limits<std::size_t>::max()) {
      return absl::InvalidArgumentError(
          "Marisa trie flat vector size exceeds SIZE_MAX");
    }
    if (size > 0) {
      if (value_size == 0) {
        // `FlatVector::operator[]` reads `units_[0]` even when `value_size ==
        // 0`.
        if (units_bytes < 8) {
          return absl::InvalidArgumentError(
              "Marisa trie flat vector units buffer is too small");
        }
      } else {
        if (size > std::numeric_limits<std::uint64_t>::max() / value_size) {
          return absl::InvalidArgumentError(
              "Marisa trie flat vector bit size overflows");
        }
        const std::uint64_t total_bits = size * value_size;
        const std::uint64_t required_bytes = (((total_bits - 1) / 64) + 1) * 8;
        if (units_bytes < required_bytes) {
          return absl::InvalidArgumentError(
              "Marisa trie flat vector units buffer is smaller than bit size");
        }
      }
    }
    out_size = size;
    return absl::OkStatus();
  }

  absl::Status SkipTail(bool& out_empty) {
    std::size_t buf_count = 0;
    std::uint64_t unused_bytes = 0;
    if (absl::Status s = SkipVector(sizeof(char), buf_count, unused_bytes);
        !s.ok()) {
      return s;
    }
    BitVectorInfo end_flags;
    if (absl::Status s = SkipBitVector(end_flags); !s.ok()) return s;
    if (end_flags.size != 0 && end_flags.size < buf_count) {
      return absl::InvalidArgumentError(
          "Marisa trie binary tail end_flags smaller than tail buffer");
    }
    out_empty = (buf_count == 0);
    return absl::OkStatus();
  }

  absl::Status CheckHeader() {
    if (remaining_ < sizeof(kMarisaHeader) ||
        std::memcmp(ptr_, kMarisaHeader, sizeof(kMarisaHeader)) != 0) {
      return absl::InvalidArgumentError("Invalid Marisa trie header");
    }
    return SkipBytes(sizeof(kMarisaHeader));
  }

 private:
  const std::uint8_t* ptr_;
  std::size_t remaining_;
};

absl::Status ValidateBitVectorIndices(const BitVectorInfo& bv,
                                      bool require_select0,
                                      bool require_select1,
                                      absl::string_view name) {
  const std::uint64_t min_ranks = (std::uint64_t{bv.size} + 511) / 512 + 1;
  if (bv.ranks_count < min_ranks) {
    return absl::InvalidArgumentError(
        absl::StrCat("Marisa trie ", name, " ranks index is too small"));
  }
  if (require_select0) {
    if (bv.num_1s >= bv.size) {
      return absl::InvalidArgumentError(
          absl::StrCat("Marisa trie ", name, " has no zero bits"));
    }
    const std::uint64_t num_0s = std::uint64_t{bv.size} - bv.num_1s;
    const std::uint64_t min_select0s = (num_0s - 1) / 512 + 2;
    if (bv.select0s_count < min_select0s) {
      return absl::InvalidArgumentError(
          absl::StrCat("Marisa trie ", name, " select0 index is too small"));
    }
  }
  if (require_select1) {
    const std::uint64_t min_select1s =
        bv.num_1s > 0 ? ((std::uint64_t{bv.num_1s} - 1) / 512 + 2) : 1;
    if (bv.select1s_count < min_select1s) {
      return absl::InvalidArgumentError(
          absl::StrCat("Marisa trie ", name, " select1 index is too small"));
    }
  }
  return absl::OkStatus();
}

// Iteratively pre-validates the Marisa trie binary structure in
// O(num_trie_levels) time and O(1) space before calling `marisa::Trie::map`,
// capping recursion depth at `MARISA_MAX_NUM_TRIES` and rejecting degenerate
// sections or undersized index/backing buffers that would crash during lookup
// or iteration.
absl::Status PreValidateMarisaTrie(absl::Span<const std::uint8_t> data) {
  MarisaCursor cursor(data);
  if (absl::Status s = cursor.CheckHeader(); !s.ok()) return s;

  std::array<std::size_t, MARISA_MAX_NUM_TRIES> level_bases_count{};
  int num_levels = 0;
  while (true) {
    if (num_levels >= MARISA_MAX_NUM_TRIES) {
      return absl::InvalidArgumentError(
          "Marisa trie nesting depth exceeds MARISA_MAX_NUM_TRIES");
    }
    BitVectorInfo louds;
    BitVectorInfo terminal_flags;
    BitVectorInfo link_flags;
    if (absl::Status s = cursor.SkipBitVector(louds); !s.ok()) return s;
    if (absl::Status s = cursor.SkipBitVector(terminal_flags); !s.ok()) {
      return s;
    }
    if (absl::Status s = cursor.SkipBitVector(link_flags); !s.ok()) return s;

    std::size_t bases_count = 0;
    std::uint64_t unused_bytes = 0;
    if (absl::Status s = cursor.SkipVector(1, bases_count, unused_bytes);
        !s.ok()) {
      return s;
    }
    std::uint64_t extras_size = 0;
    if (absl::Status s = cursor.SkipFlatVector(extras_size); !s.ok()) return s;

    bool tail_empty = false;
    if (absl::Status s = cursor.SkipTail(tail_empty); !s.ok()) return s;

    if (louds.size < 4 || louds.num_1s == 0) {
      return absl::InvalidArgumentError(
          "Marisa trie has degenerate louds bitvector");
    }
    if (absl::Status s =
            ValidateBitVectorIndices(louds, /*require_select0=*/num_levels == 0,
                                     /*require_select1=*/true, "louds");
        !s.ok()) {
      return s;
    }
    if (absl::Status s =
            ValidateBitVectorIndices(link_flags, /*require_select0=*/false,
                                     /*require_select1=*/false, "link_flags");
        !s.ok()) {
      return s;
    }
    if (num_levels == 0) {
      if (terminal_flags.size < 2) {
        return absl::InvalidArgumentError(
            "Marisa trie has degenerate terminal_flags bitvector");
      }
      if (absl::Status s = ValidateBitVectorIndices(
              terminal_flags, /*require_select0=*/false,
              /*require_select1=*/true, "terminal_flags");
          !s.ok()) {
        return s;
      }
    }

    const std::size_t required_nodes =
        std::max<std::size_t>(louds.num_1s, (louds.size / 2) - 1);
    if (bases_count < required_nodes) {
      return absl::InvalidArgumentError(
          "Marisa trie bases section smaller than node count");
    }
    if (link_flags.size < required_nodes) {
      return absl::InvalidArgumentError(
          "Marisa trie link_flags smaller than node count");
    }
    if (extras_size < link_flags.num_1s) {
      return absl::InvalidArgumentError(
          "Marisa trie extras smaller than link count");
    }
    if (num_levels == 0 && terminal_flags.size < required_nodes) {
      return absl::InvalidArgumentError(
          "Marisa trie terminal_flags smaller than node count");
    }

    level_bases_count[num_levels] = bases_count;
    ++num_levels;
    if (link_flags.num_1s == 0 || !tail_empty) {
      break;
    }
  }

  for (int i = 0; i < num_levels; ++i) {
    std::size_t cache_count = 0;
    std::uint64_t unused_bytes = 0;
    if (absl::Status s =
            cursor.SkipVector(kCacheEntryBytes, cache_count, unused_bytes);
        !s.ok()) {
      return s;
    }
    if (cache_count == 0 || (cache_count & (cache_count - 1)) != 0) {
      return absl::InvalidArgumentError(
          "Marisa trie cache size must be a non-zero power of two");
    }
    std::uint32_t num_l1_nodes = 0;
    std::uint32_t config_flags = 0;
    if (absl::Status s = cursor.ReadPod(num_l1_nodes); !s.ok()) return s;
    if (absl::Status s = cursor.ReadPod(config_flags); !s.ok()) return s;
    if (num_l1_nodes >= level_bases_count[num_levels - 1 - i]) {
      return absl::InvalidArgumentError(
          "Marisa trie num_l1_nodes exceeds bases count");
    }
  }

  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<marisa::Trie> MapMarisaTrie(
    absl::Span<const std::uint8_t> data) {
  if (data.empty()) {
    return absl::InvalidArgumentError("Marisa trie data is empty");
  }
  if (data.data() == nullptr) {
    return absl::InvalidArgumentError("Marisa trie data pointer is null");
  }
  if (reinterpret_cast<std::uintptr_t>(data.data()) %
          kRequiredMarisaTrieAlignment !=
      0) {
    return absl::InvalidArgumentError(absl::StrCat("Marisa trie data is not ",
                                                   kRequiredMarisaTrieAlignment,
                                                   "-byte aligned"));
  }
  if (absl::Status s = PreValidateMarisaTrie(data); !s.ok()) {
    return s;
  }

  marisa::Trie trie;
  try {
    trie.map(data.data(), data.size());
  } catch (const std::bad_alloc&) {
    // Use an inlined status with an empty message to avoid heap allocations
    // while handling OOM.
    return absl::Status(absl::StatusCode::kResourceExhausted, "");
  } catch (const std::exception& e) {
    return absl::InvalidArgumentError(
        absl::StrCat("Failed to map Marisa trie: ", e.what()));
  } catch (...) {
    return absl::InvalidArgumentError(
        "Failed to map Marisa trie: unknown exception");
  }
  return trie;
}

}  // namespace subako_nlp::hamlex
