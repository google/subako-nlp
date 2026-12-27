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

#include "subako_nlp/hamlex/trie.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "flatbuffers/vector.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "marisa/agent.h"
#include "marisa/trie.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/hamlex/entry_list_trie.lite.fbs.h"
#include "subako_nlp/hamlex/marisa_trie_map.h"
#include "subako_nlp/hamlex/testing/trie_data.h"

namespace subako_nlp::hamlex {
namespace {

using ::absl_testing::StatusIs;
using ::subako_nlp::hamlex_testing::BuildTrieData;
using ::subako_nlp::hamlex_testing::TrieData;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::Field;
using ::testing::IsEmpty;
using ::testing::Not;

// An owned trie value, used because `Trie::Value` cannot outlive the iterator.
struct TrieValue {
  explicit TrieValue(Trie::Value value) : key(value.key), id(value.id) {}

  std::string key;
  std::uint32_t id;
};

std::vector<TrieValue> SearchResultsToVector(
    const Trie::SearchResults& results) {
  std::vector<TrieValue> result;
  for (const Trie::Value& value : results) result.emplace_back(value);
  return result;
}

auto KeyEq(absl::string_view key) -> auto {
  return Field("key", &TrieValue::key, Eq(key));
}

TEST(TrieTest, GetAllTest) {
  const TrieData trie_data = BuildTrieData({"a", "ab", "b", "bc"});
  const Trie trie{trie_data.data()};
  std::vector<TrieValue> values;
  for (const Trie::Value& value : trie) values.emplace_back(value);
  EXPECT_THAT(values,
              ElementsAre(KeyEq("a"), KeyEq("ab"), KeyEq("b"), KeyEq("bc")));
}

TEST(TrieTest, GetTest) {
  const TrieData trie_data = BuildTrieData({"a", "ab", "b", "bc"});
  const Trie trie{trie_data.data()};

  const Trie::Id a_id = trie["a"];
  ASSERT_THAT(a_id, Not(Eq(Trie::kInvalidId)));
  EXPECT_THAT(trie[a_id], Eq("a"));

  EXPECT_THAT(trie["c"], Eq(Trie::kInvalidId));
}

TEST(TrieTest, ContainsTest) {
  const TrieData trie_data = BuildTrieData({"a", "ab"});
  const Trie trie{trie_data.data()};
  EXPECT_TRUE(trie.contains("a"));
  EXPECT_TRUE(trie.contains("ab"));
  EXPECT_FALSE(trie.contains("abc"));
  EXPECT_FALSE(trie.contains("b"));
}

TEST(TrieTest, SizeTest) {
  const TrieData trie_data = BuildTrieData({"a", "ab"});
  const Trie trie{trie_data.data()};
  EXPECT_FALSE(trie.empty());
  EXPECT_EQ(trie.size(), 2);
}

TEST(TrieTest, SearchSizeTest) {
  const TrieData trie_data = BuildTrieData({"a", "ab"});
  const Trie trie{trie_data.data()};

  const auto search = trie.PrefixSearch("abc");
  EXPECT_EQ(search.size(), 2);
}

TEST(TrieTest, SearchEmptyTest) {
  const TrieData trie_data = BuildTrieData({"a", "ab"});
  const Trie trie{trie_data.data()};

  const auto search = trie.PrefixSearch("c");
  EXPECT_EQ(search.size(), 0);
  EXPECT_TRUE(search.empty());
}

TEST(TrieTest, PrefixSearchTest) {
  const TrieData trie_data = BuildTrieData({"a", "ab", "b", "bc"});
  const Trie trie{trie_data.data()};
  {
    auto search = trie.PrefixSearch("abc");
    const std::vector<TrieValue> results = SearchResultsToVector(search);
    EXPECT_THAT(results, ElementsAre(KeyEq("a"), KeyEq("ab")));
  }
  {
    auto search = trie.PrefixSearch("c");
    const std::vector<TrieValue> results = SearchResultsToVector(search);
    EXPECT_THAT(results, IsEmpty());
  }
}

TEST(TrieTest, PredictiveSearchTest) {
  const TrieData trie_data = BuildTrieData({"a", "ab", "b", "bc"});
  const Trie trie{trie_data.data()};
  {
    const auto search = trie.PredictiveSearch("a");
    const std::vector<TrieValue> results = SearchResultsToVector(search);
    EXPECT_THAT(results, ElementsAre(KeyEq("a"), KeyEq("ab")));
  }
  {
    const auto search = trie.PredictiveSearch("");
    const std::vector<TrieValue> results = SearchResultsToVector(search);
    EXPECT_THAT(results,
                ElementsAre(KeyEq("a"), KeyEq("ab"), KeyEq("b"), KeyEq("bc")));
  }
  {
    const auto search = trie.PrefixSearch("c");
    const std::vector<TrieValue> results = SearchResultsToVector(search);
    EXPECT_THAT(results, IsEmpty());
  }
}

TEST(TrieTest, PostfixIncrementBeginTest) {
  const TrieData trie_data = BuildTrieData({"a", "b"});
  const Trie trie{trie_data.data()};

  auto it = trie.begin();
  auto result = it++;
  EXPECT_EQ((*result).key, "a");
  EXPECT_EQ((*it).key, "b");
}

TEST(TrieTest, PostfixIncrementPrefixSearchTest) {
  const TrieData trie_data = BuildTrieData({"a", "ab"});
  const Trie trie{trie_data.data()};

  Trie::SearchResults search_results = trie.PrefixSearch("abc");
  auto it = search_results.begin();
  EXPECT_EQ((*it).key, "a");
  auto result = it++;
  EXPECT_EQ((*result).key, "a");
  EXPECT_EQ((*it).key, "ab");
}

TEST(TrieTest, FromValidSpanTest) {
  const TrieData trie_data = BuildTrieData({"a", "ab", "b", "bc"});
  ABSL_ASSERT_OK_AND_ASSIGN(const Trie trie, Trie::From(trie_data.data()));

  EXPECT_EQ(trie.size(), 4);
  EXPECT_TRUE(trie.contains("a"));
  EXPECT_TRUE(trie.contains("ab"));
  EXPECT_TRUE(trie.contains("b"));
  EXPECT_TRUE(trie.contains("bc"));
  EXPECT_FALSE(trie.contains("c"));
}

TEST(TrieTest, FromValidEmptyKeySetTrieTest) {
  const TrieData trie_data = BuildTrieData({});
  ABSL_ASSERT_OK_AND_ASSIGN(const Trie trie, Trie::From(trie_data.data()));

  EXPECT_TRUE(trie.empty());
  EXPECT_EQ(trie.size(), 0);
  EXPECT_FALSE(trie.contains("a"));
}

TEST(TrieTest, FromValidFlatBufferVectorTest) {
  const TrieData trie_data = BuildTrieData({"alpha", "beta", "gamma"});

  flatbuffers::FlatBufferBuilder fbb;
  fbb.ForceVectorAlignment(trie_data.data().size(), sizeof(std::uint8_t), 8);
  const auto vec_offset =
      fbb.CreateVector(trie_data.data().data(), trie_data.data().size());
  fbb.Finish(CreateEntryListTrieFb(fbb, vec_offset));

  // Copy into an 8-byte aligned buffer so root alignment is guaranteed.
  const TrieData aligned_fb(absl::string_view(
      reinterpret_cast<const char*>(fbb.GetBufferPointer()), fbb.GetSize()));
  const auto* fb =
      flatbuffers::GetRoot<EntryListTrieFb>(aligned_fb.data().data());
  ASSERT_NE(fb->trie_data(), nullptr);

  ABSL_ASSERT_OK_AND_ASSIGN(const Trie trie, Trie::From(fb->trie_data()));
  EXPECT_EQ(trie.size(), 3);
  EXPECT_TRUE(trie.contains("alpha"));
  EXPECT_TRUE(trie.contains("beta"));
  EXPECT_TRUE(trie.contains("gamma"));
  EXPECT_FALSE(trie.contains("delta"));
}

TEST(TrieTest, FromNullFlatBufferVectorTest) {
  const flatbuffers::Vector<std::uint8_t>* null_vector = nullptr;
  EXPECT_THAT(Trie::From(null_vector),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(TrieTest, FromEmptySpanTest) {
  EXPECT_THAT(Trie::From(absl::Span<const std::uint8_t>{}),
              StatusIs(absl::StatusCode::kInvalidArgument));

  alignas(8) const std::array<std::uint8_t, 8> aligned_buf{};
  EXPECT_THAT(Trie::From(absl::MakeConstSpan(aligned_buf.data(), 0)),
              StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_THAT(Trie::From(absl::Span<const std::uint8_t>(nullptr, 16)),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(TrieTest, FromMisalignedBufferTest) {
  const TrieData trie_data = BuildTrieData({"a", "ab", "b"});
  const std::size_t size = trie_data.data().size();

  // Copy valid trie bytes at 1-byte and 2-byte misaligned offsets.
  std::vector<std::uint8_t> storage(size + 16, 0);
  const auto base_addr = reinterpret_cast<std::uintptr_t>(storage.data());
  const std::size_t aligned_offset = (8 - (base_addr % 8)) % 8;
  for (const std::size_t misalign : {std::size_t{1}, std::size_t{2}}) {
    std::memcpy(storage.data() + aligned_offset + misalign,
                trie_data.data().data(), size);
    EXPECT_THAT(Trie::From(absl::MakeConstSpan(
                    storage.data() + aligned_offset + misalign, size)),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Copy valid trie bytes at a 4-byte (non-8-byte) aligned offset.
  std::memcpy(storage.data() + aligned_offset + 4, trie_data.data().data(),
              size);
  const auto four_byte_aligned =
      absl::MakeConstSpan(storage.data() + aligned_offset + 4, size);
#ifndef __ANDROID__
  // On non-Android platforms, 4-byte (non-8-byte) alignment must also fail.
  EXPECT_THAT(Trie::From(four_byte_aligned),
              StatusIs(absl::StatusCode::kInvalidArgument));
#else
  // On Android, 4-byte alignment is accepted.
  ABSL_ASSERT_OK_AND_ASSIGN(const Trie trie, Trie::From(four_byte_aligned));
  EXPECT_EQ(trie.size(), 3);
  EXPECT_TRUE(trie.contains("a"));
  EXPECT_TRUE(trie.contains("ab"));
  EXPECT_TRUE(trie.contains("b"));
#endif
}

TEST(TrieTest, FromInvalidHeaderBytesTest) {
  alignas(8) std::array<std::uint8_t, 64> invalid_bytes{};
  EXPECT_THAT(Trie::From(invalid_bytes),
              StatusIs(absl::StatusCode::kInvalidArgument));

  invalid_bytes.fill(0xAB);
  EXPECT_THAT(Trie::From(invalid_bytes),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(TrieTest, FromTruncatedValidTrieTest) {
  const TrieData trie_data =
      BuildTrieData({"a", "ab", "b", "bc", "hello", "world"});
  const absl::Span<const std::uint8_t> full_data = trie_data.data();
  ASSERT_GT(full_data.size(), 16);

  // Every truncated prefix retains 8-byte alignment and triggers an exception
  // inside `marisa::Trie::map`, which must be returned as InvalidArgumentError.
  for (std::size_t len = 1; len < full_data.size(); ++len) {
    EXPECT_THAT(Trie::From(full_data.subspan(0, len)),
                StatusIs(absl::StatusCode::kInvalidArgument))
        << "Expected InvalidArgumentError for truncated length " << len;
  }
}

TEST(TrieTest, FromCorruptValidTrieBytesTest) {
  const TrieData trie_data =
      BuildTrieData({"a", "ab", "b", "bc", "hello", "world"});
  const absl::Span<const std::uint8_t> full_data = trie_data.data();
  ASSERT_GT(full_data.size(), 24);

  // Corrupt the serialized size field immediately after the 16-byte header.
  {
    std::string corrupted(reinterpret_cast<const char*>(full_data.data()),
                          full_data.size());
    for (std::size_t i = 16; i < 24; ++i) {
      corrupted[i] = '\xFF';
    }
    const TrieData aligned_corrupted(corrupted);
    EXPECT_THAT(Trie::From(aligned_corrupted.data()),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Corrupt the trailing config flags to trigger a config-parse exception.
  {
    std::string corrupted(reinterpret_cast<const char*>(full_data.data()),
                          full_data.size());
    for (std::size_t i = corrupted.size() - 4; i < corrupted.size(); ++i) {
      corrupted[i] = '\xFF';
    }
    const TrieData aligned_corrupted(corrupted);
    EXPECT_THAT(Trie::From(aligned_corrupted.data()),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(MapMarisaTrieTest, ValidAndInvalidBuffersTest) {
  const TrieData trie_data = BuildTrieData({"foo", "bar"});
  ABSL_ASSERT_OK_AND_ASSIGN(const marisa::Trie trie,
                            MapMarisaTrie(trie_data.data()));
  EXPECT_EQ(trie.size(), 2);
  marisa::Agent agent;
  agent.set_query("foo");
  EXPECT_TRUE(trie.lookup(agent));

  EXPECT_THAT(MapMarisaTrie(trie_data.data().subspan(0, 16)),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(MapMarisaTrieTest, AcceptsMultiLevelTrieTest) {
  // Keys with shared long branches cause Marisa to build a nested multi-level
  // trie (default 3 tries), exercising level > 0 pre-validation where
  // `terminal_flags_` and `louds_.select0s_` are legitimately empty.
  const TrieData trie_data = BuildTrieData({
      "aaaaaaaa_bbbbbbbb_1",
      "aaaaaaaa_bbbbbbbb_2",
      "aaaaaaaa_cccccccc_1",
      "aaaaaaaa_cccccccc_2",
      "dddddddd_bbbbbbbb_1",
      "dddddddd_bbbbbbbb_2",
      "dddddddd_cccccccc_1",
      "dddddddd_cccccccc_2",
  });
  ABSL_ASSERT_OK_AND_ASSIGN(const marisa::Trie trie,
                            MapMarisaTrie(trie_data.data()));
  ASSERT_GT(trie.num_tries(), 1);
  EXPECT_EQ(trie.size(), 8);
  ABSL_ASSERT_OK_AND_ASSIGN(const Trie hamlex_trie,
                            Trie::From(trie_data.data()));
  EXPECT_TRUE(hamlex_trie.contains("aaaaaaaa_bbbbbbbb_1"));
  EXPECT_TRUE(hamlex_trie.contains("dddddddd_cccccccc_2"));
  EXPECT_FALSE(hamlex_trie.contains("missing"));
}

template <typename T>
void AppendPod(std::string& out, const T& value) {
  out.append(reinterpret_cast<const char*>(&value), sizeof(T));
}

void AppendZeroVector(std::string& out, std::uint64_t byte_size) {
  AppendPod<std::uint64_t>(out, byte_size);
  out.append(byte_size, '\0');
  const std::size_t pad = (8 - (byte_size % 8)) % 8;
  out.append(pad, '\0');
}

void AppendBitVector(std::string& out, std::uint64_t units_bytes,
                     std::uint32_t size, std::uint32_t num_1s,
                     std::uint64_t ranks_bytes, std::uint64_t select0s_bytes,
                     std::uint64_t select1s_bytes) {
  AppendZeroVector(out, units_bytes);
  AppendPod<std::uint32_t>(out, size);
  AppendPod<std::uint32_t>(out, num_1s);
  AppendZeroVector(out, ranks_bytes);
  AppendZeroVector(out, select0s_bytes);
  AppendZeroVector(out, select1s_bytes);
}

std::string MakeHeaderPayload() {
  static constexpr char kHeader[16] = "We love Marisa.";
  return std::string(kHeader, sizeof(kHeader));
}

void AppendFlatVector(std::string& out, std::uint64_t units_bytes,
                      std::uint32_t value_size, std::uint32_t mask,
                      std::uint64_t size) {
  AppendZeroVector(out, units_bytes);
  AppendPod<std::uint32_t>(out, value_size);
  AppendPod<std::uint32_t>(out, mask);
  AppendPod<std::uint64_t>(out, size);
}

void AppendEmptyTail(std::string& out) {
  AppendZeroVector(out, 0);                // buf_
  AppendBitVector(out, 0, 0, 0, 0, 0, 0);  // end_flags_
}

struct SyntheticLevel {
  std::uint64_t louds_units = 8;
  std::uint32_t louds_size = 4;
  std::uint32_t louds_ones = 1;
  std::uint64_t louds_ranks = 24;    // 2 entries
  std::uint64_t louds_select0s = 8;  // 2 entries
  std::uint64_t louds_select1s = 8;  // 2 entries
  std::uint64_t term_units = 8;
  std::uint32_t term_size = 2;
  std::uint32_t term_ones = 0;
  std::uint64_t term_ranks = 24;    // 2 entries
  std::uint64_t term_select1s = 4;  // 1 sentinel when term_ones == 0
  std::uint64_t link_units = 8;
  std::uint32_t link_size = 1;
  std::uint32_t link_ones = 0;
  std::uint64_t link_ranks = 24;  // 2 entries
  std::uint64_t bases_bytes = 1;
  std::uint64_t extras_units = 0;
  std::uint32_t extras_val_size = 0;
  std::uint64_t extras_size = 0;
  std::uint64_t tail_buf_bytes = 0;
  std::uint32_t tail_end_flags_size = 0;
  std::uint64_t tail_end_flags_units = 0;
  std::uint64_t cache_bytes = 12;  // 1 entry (power of 2)
  std::uint32_t num_l1_nodes = 0;
  std::uint32_t config_flags = 0;
};

std::string BuildSyntheticSingleLevel(const SyntheticLevel& lvl) {
  std::string payload = MakeHeaderPayload();
  AppendBitVector(payload, lvl.louds_units, lvl.louds_size, lvl.louds_ones,
                  lvl.louds_ranks, lvl.louds_select0s, lvl.louds_select1s);
  AppendBitVector(payload, lvl.term_units, lvl.term_size, lvl.term_ones,
                  lvl.term_ranks, 0, lvl.term_select1s);
  AppendBitVector(payload, lvl.link_units, lvl.link_size, lvl.link_ones,
                  lvl.link_ranks, 0, 0);
  AppendZeroVector(payload, lvl.bases_bytes);
  AppendFlatVector(payload, lvl.extras_units, lvl.extras_val_size, 0,
                   lvl.extras_size);
  AppendZeroVector(payload, lvl.tail_buf_bytes);
  AppendBitVector(payload, lvl.tail_end_flags_units, lvl.tail_end_flags_size, 0,
                  0, 0, 0);
  AppendZeroVector(payload, lvl.cache_bytes);
  AppendPod<std::uint32_t>(payload, lvl.num_l1_nodes);
  AppendPod<std::uint32_t>(payload, lvl.config_flags);
  return payload;
}

TEST(MapMarisaTrieTest, RejectsDegenerateZeroSizedSectionsTest) {
  // All zero-sized sections with a valid 16-byte header pass
  // `marisa::Trie::map` but crash on lookup/iteration (`cache_mask_ ==
  // SIZE_MAX`).
  SyntheticLevel lvl{};
  lvl.louds_units = lvl.louds_size = lvl.louds_ones = 0;
  lvl.louds_ranks = lvl.louds_select0s = lvl.louds_select1s = 0;
  lvl.term_units = lvl.term_size = lvl.term_ranks = lvl.term_select1s = 0;
  lvl.link_units = lvl.link_size = lvl.link_ranks = 0;
  lvl.bases_bytes = lvl.cache_bytes = 0;
  const TrieData aligned(BuildSyntheticSingleLevel(lvl));
  EXPECT_THAT(MapMarisaTrie(aligned.data()),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(MapMarisaTrieTest, RejectsNonPowerOfTwoCacheSizeTest) {
  SyntheticLevel lvl{};
  lvl.cache_bytes = 36;  // 3 entries (not a power of two).
  const TrieData aligned(BuildSyntheticSingleLevel(lvl));
  EXPECT_THAT(MapMarisaTrie(aligned.data()),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(MapMarisaTrieTest, RejectsBitVectorWithEmptyUnitsTest) {
  SyntheticLevel lvl{};
  lvl.link_units = 0;  // Non-zero link_flags with empty units_.
  const TrieData aligned(BuildSyntheticSingleLevel(lvl));
  EXPECT_THAT(MapMarisaTrie(aligned.data()),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(MapMarisaTrieTest, RejectsUndersizedBitVectorIndicesTest) {
  // louds.size < 4 leaves num_nodes() == 0 and can read out of bounds.
  for (const std::uint32_t bad_louds_size :
       {std::uint32_t{2}, std::uint32_t{3}}) {
    SyntheticLevel lvl{};
    lvl.louds_size = bad_louds_size;
    const TrieData aligned(BuildSyntheticSingleLevel(lvl));
    EXPECT_THAT(MapMarisaTrie(aligned.data()),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  // Missing link_flags ranks.
  {
    SyntheticLevel lvl{};
    lvl.link_ranks = 0;
    const TrieData aligned(BuildSyntheticSingleLevel(lvl));
    EXPECT_THAT(MapMarisaTrie(aligned.data()),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  // Level-0 louds with zero 0-bits (`num_1s == size`).
  {
    SyntheticLevel lvl{};
    lvl.louds_ones = lvl.louds_size;
    const TrieData aligned(BuildSyntheticSingleLevel(lvl));
    EXPECT_THAT(MapMarisaTrie(aligned.data()),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  // Level-0 louds with only 1 select0 entry (needs >= 2).
  {
    SyntheticLevel lvl{};
    lvl.louds_select0s = 4;
    const TrieData aligned(BuildSyntheticSingleLevel(lvl));
    EXPECT_THAT(MapMarisaTrie(aligned.data()),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  // Level-0 louds with only 1 select1 entry when num_1s == 1 (needs >= 2).
  {
    SyntheticLevel lvl{};
    lvl.louds_select1s = 4;
    const TrieData aligned(BuildSyntheticSingleLevel(lvl));
    EXPECT_THAT(MapMarisaTrie(aligned.data()),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  // Undersized louds ranks for size == 4 (needs >= 2 entries = 24 bytes).
  {
    SyntheticLevel lvl{};
    lvl.louds_ranks = 12;
    const TrieData aligned(BuildSyntheticSingleLevel(lvl));
    EXPECT_THAT(MapMarisaTrie(aligned.data()),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(MapMarisaTrieTest, RejectsUndersizedFlatVectorTailAndNodeCountsTest) {
  // Non-empty extras FlatVector with empty units_ buffer (value_size == 0).
  {
    SyntheticLevel lvl{};
    lvl.extras_size = 1;
    lvl.extras_units = 0;
    const TrieData aligned(BuildSyntheticSingleLevel(lvl));
    EXPECT_THAT(MapMarisaTrie(aligned.data()),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  // Non-empty extras FlatVector with units_ too small for size * value_size.
  {
    SyntheticLevel lvl{};
    lvl.extras_size = 10;
    lvl.extras_val_size = 8;  // needs 80 bits -> 16 bytes
    lvl.extras_units = 8;
    const TrieData aligned(BuildSyntheticSingleLevel(lvl));
    EXPECT_THAT(MapMarisaTrie(aligned.data()),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  // Binary tail with end_flags smaller than tail buffer.
  {
    SyntheticLevel lvl{};
    lvl.tail_buf_bytes = 8;
    lvl.tail_end_flags_size = 4;
    lvl.tail_end_flags_units = 8;
    const TrieData aligned(BuildSyntheticSingleLevel(lvl));
    EXPECT_THAT(MapMarisaTrie(aligned.data()),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  // extras_size < link_flags.num_1s (with non-empty tail so single-level).
  {
    SyntheticLevel lvl{};
    lvl.link_ones = 1;
    lvl.extras_size = 0;
    lvl.tail_buf_bytes = 2;
    const TrieData aligned(BuildSyntheticSingleLevel(lvl));
    EXPECT_THAT(MapMarisaTrie(aligned.data()),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  // bases_count < louds.num_1s.
  {
    SyntheticLevel lvl{};
    lvl.louds_size = 6;
    lvl.louds_ones = 2;
    lvl.bases_bytes = 1;
    lvl.link_size = 2;
    lvl.term_size = 3;
    const TrieData aligned(BuildSyntheticSingleLevel(lvl));
    EXPECT_THAT(MapMarisaTrie(aligned.data()),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  // link_flags.size < louds.num_1s.
  {
    SyntheticLevel lvl{};
    lvl.louds_size = 6;
    lvl.louds_ones = 2;
    lvl.bases_bytes = 2;
    lvl.link_size = 1;
    lvl.term_size = 3;
    const TrieData aligned(BuildSyntheticSingleLevel(lvl));
    EXPECT_THAT(MapMarisaTrie(aligned.data()),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  // Level-0 terminal_flags.size < louds.num_1s.
  {
    SyntheticLevel lvl{};
    lvl.louds_size = 8;
    lvl.louds_ones = 3;
    lvl.bases_bytes = 3;
    lvl.link_size = 3;
    lvl.term_size = 2;
    const TrieData aligned(BuildSyntheticSingleLevel(lvl));
    EXPECT_THAT(MapMarisaTrie(aligned.data()),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  // num_l1_nodes >= bases_count.
  {
    SyntheticLevel lvl{};
    lvl.num_l1_nodes = 1;  // bases_bytes == 1
    const TrieData aligned(BuildSyntheticSingleLevel(lvl));
    EXPECT_THAT(MapMarisaTrie(aligned.data()),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(MapMarisaTrieTest, RejectsExcessiveNestingDepthTest) {
  // Build 130 nested trie levels (> MARISA_MAX_NUM_TRIES == 127), each with
  // link_flags.num_1s == 1 and empty tail so `LoudsTrie::map_` would recurse
  // 130 times without pre-validation.
  constexpr int kLevels = 130;
  std::string payload = MakeHeaderPayload();
  for (int i = 0; i < kLevels; ++i) {
    AppendBitVector(payload, 8, 4, 1, 24, i == 0 ? 8 : 0, 8);  // louds_
    if (i == 0) {
      AppendBitVector(payload, 8, 2, 0, 24, 0, 4);  // terminal_flags_
    } else {
      AppendBitVector(payload, 0, 0, 0, 0, 0, 0);  // nested terminal_flags_
    }
    const std::uint32_t link_ones = (i + 1 < kLevels) ? 1 : 0;
    AppendBitVector(payload, 8, 1, link_ones, 24, 0, 0);  // link_flags_
    AppendZeroVector(payload, 1);                         // bases_
    AppendFlatVector(payload, link_ones ? 8 : 0, 0, 0, link_ones);  // extras_
    AppendEmptyTail(payload);                                       // tail_
  }
  for (int i = 0; i < kLevels; ++i) {
    AppendZeroVector(payload, 12);         // cache_ (1 entry)
    AppendPod<std::uint32_t>(payload, 0);  // num_l1_nodes_
    AppendPod<std::uint32_t>(payload, 0);  // config_flags_
  }

  const TrieData aligned(payload);
  EXPECT_THAT(MapMarisaTrie(aligned.data()),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace subako_nlp::hamlex
