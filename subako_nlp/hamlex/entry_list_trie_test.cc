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

#include "subako_nlp/hamlex/entry_list_trie.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "flatbuffers/vector.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/hamlex/builder/list_offsets_builder.h"
#include "subako_nlp/hamlex/decoders/single_byte_decoder.h"
#include "subako_nlp/hamlex/entry_list_trie.lite.fbs.h"
#include "subako_nlp/hamlex/field_decoder.h"
#include "subako_nlp/hamlex/testing/trie_data.h"
#include "subako_nlp/int_encoding/int_encode.h"

namespace subako_nlp::hamlex {
namespace {

using ::absl_testing::StatusIs;
using ::subako_nlp::hamlex_testing::BuildTrieDataWithIdMapping;
using ::subako_nlp::hamlex_testing::TrieData;
using ::testing::VariantWith;

using TestFieldsDecoder =
    FieldsDecoder<FieldDecoder</*Id=*/0, SingleByteDecoder<char>>>;

struct ValidEntryListComponents {
  subako_nlp::hamlex_testing::TrieDataWithIdMapping trie_data;
  std::string entries_data;
  ListOffsetsBuilderResult list_offsets_data;
};

ValidEntryListComponents MakeValidEntryListComponents() {
  auto trie_data = BuildTrieDataWithIdMapping({"a", "b", "c"});

  std::array<std::string, 3> encoded_entries;
  {
    std::string& entry_data = encoded_entries[trie_data.id("a")];
    EncodeVarint32(&entry_data, 0b1);
    entry_data += 'A';
  }
  {
    std::string& entry_data = encoded_entries[trie_data.id("b")];
    EncodeVarint32(&entry_data, 0b1);
    entry_data += 'B';
  }
  {
    // Encode a reference to A.
    std::string& entry_data = encoded_entries[trie_data.id("c")];
    EncodeVarint32(&entry_data, trie_data.id("a"));
  }

  std::string entries_data = absl::StrJoin(encoded_entries, "");
  ListOffsetsBuilderResult list_offsets_data =
      BuildListOffsetsFromStrings(encoded_entries);

  return {std::move(trie_data), std::move(entries_data),
          std::move(list_offsets_data)};
}

TrieData BuildEntryListTrieFbBuffer(absl::Span<const std::uint8_t> trie_data,
                                    bool include_trie_data,
                                    absl::string_view entry_list_data,
                                    bool include_entry_list_data,
                                    absl::string_view entry_list_offsets,
                                    bool include_entry_list_offsets) {
  flatbuffers::FlatBufferBuilder fbb;
  flatbuffers::Offset<flatbuffers::Vector<std::uint8_t>> trie_offset = 0;
  if (include_trie_data) {
    fbb.ForceVectorAlignment(trie_data.size(), sizeof(std::uint8_t), 8);
    trie_offset = fbb.CreateVector(trie_data.data(), trie_data.size());
  }
  flatbuffers::Offset<flatbuffers::Vector<std::uint8_t>> data_offset = 0;
  if (include_entry_list_data) {
    data_offset = fbb.CreateVector(
        reinterpret_cast<const std::uint8_t*>(entry_list_data.data()),
        entry_list_data.size());
  }
  flatbuffers::Offset<flatbuffers::Vector<std::uint8_t>> offsets_offset = 0;
  if (include_entry_list_offsets) {
    fbb.ForceVectorAlignment(entry_list_offsets.size(), sizeof(std::uint8_t),
                             8);
    offsets_offset = fbb.CreateVector(
        reinterpret_cast<const std::uint8_t*>(entry_list_offsets.data()),
        entry_list_offsets.size());
  }
  fbb.Finish(
      CreateEntryListTrieFb(fbb, trie_offset, data_offset, offsets_offset));
  return TrieData(absl::string_view(
      reinterpret_cast<const char*>(fbb.GetBufferPointer()), fbb.GetSize()));
}

TEST(EntryListTrieTest, BasicTest) {
  const auto components = MakeValidEntryListComponents();

  ABSL_ASSERT_OK_AND_ASSIGN(
      auto entry_list_trie,
      EntryListTrie<TestFieldsDecoder>::From(
          components.trie_data.data(),
          TestFieldsDecoder{SingleByteDecoder<char>{}}, components.entries_data,
          components.list_offsets_data.data()));

  auto it = entry_list_trie.begin();
  EXPECT_EQ((*it).key, "a");
  EXPECT_THAT((*it).value.begin()->begin()->value(), VariantWith<char>('A'));

  ++it;
  EXPECT_EQ((*it).key, "b");
  EXPECT_THAT((*it).value.begin()->begin()->value(), VariantWith<char>('B'));

  ++it;
  EXPECT_EQ((*it).key, "c");
  EXPECT_THAT((*it).value.begin()->begin()->value(), VariantWith<char>('A'));

  ++it;
  EXPECT_EQ(it, entry_list_trie.end());
}

TEST(EntryListTrieTest, FromFlatBufferValidTest) {
  const auto components = MakeValidEntryListComponents();
  const TrieData fb_buf = BuildEntryListTrieFbBuffer(
      components.trie_data.data(), /*include_trie_data=*/true,
      components.entries_data, /*include_entry_list_data=*/true,
      components.list_offsets_data.data(), /*include_entry_list_offsets=*/true);
  const auto* fb = flatbuffers::GetRoot<EntryListTrieFb>(fb_buf.data().data());

  ABSL_ASSERT_OK_AND_ASSIGN(
      auto entry_list_trie,
      EntryListTrie<TestFieldsDecoder>::From(
          *fb, TestFieldsDecoder{SingleByteDecoder<char>{}}));
  EXPECT_EQ(entry_list_trie.size(), 3);
  EXPECT_TRUE(entry_list_trie.contains("a"));
  EXPECT_TRUE(entry_list_trie.contains("b"));
  EXPECT_TRUE(entry_list_trie.contains("c"));

  ABSL_ASSERT_OK_AND_ASSIGN(
      auto decoder, EntryListMapValueDecoder<TestFieldsDecoder>::From(
                        *fb, TestFieldsDecoder{SingleByteDecoder<char>{}}));
  EXPECT_THAT(
      decoder.Decode(components.trie_data.id("a")).begin()->begin()->value(),
      VariantWith<char>('A'));
}

TEST(EntryListTrieTest, InvalidTrieDataReturnsError) {
  EXPECT_THAT(EntryListTrie<TestFieldsDecoder>::From(
                  {}, TestFieldsDecoder{SingleByteDecoder<char>{}}, "", ""),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(EntryListTrieTest, FromFlatBufferNullTrieDataReturnsError) {
  const auto components = MakeValidEntryListComponents();
  const TrieData fb_buf = BuildEntryListTrieFbBuffer(
      {}, /*include_trie_data=*/false, components.entries_data,
      /*include_entry_list_data=*/true, components.list_offsets_data.data(),
      /*include_entry_list_offsets=*/true);
  const auto* fb = flatbuffers::GetRoot<EntryListTrieFb>(fb_buf.data().data());
  ASSERT_EQ(fb->trie_data(), nullptr);

  EXPECT_THAT(EntryListTrie<TestFieldsDecoder>::From(
                  *fb, TestFieldsDecoder{SingleByteDecoder<char>{}}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(EntryListTrieTest, FromFlatBufferNullEntryListDataReturnsError) {
  const auto components = MakeValidEntryListComponents();
  const TrieData fb_buf = BuildEntryListTrieFbBuffer(
      components.trie_data.data(), /*include_trie_data=*/true, "",
      /*include_entry_list_data=*/false, components.list_offsets_data.data(),
      /*include_entry_list_offsets=*/true);
  const auto* fb = flatbuffers::GetRoot<EntryListTrieFb>(fb_buf.data().data());
  ASSERT_EQ(fb->entry_list_data(), nullptr);

  EXPECT_THAT(EntryListMapValueDecoder<TestFieldsDecoder>::From(
                  *fb, TestFieldsDecoder{SingleByteDecoder<char>{}}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(EntryListTrie<TestFieldsDecoder>::From(
                  *fb, TestFieldsDecoder{SingleByteDecoder<char>{}}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(EntryListTrieTest, FromFlatBufferNullEntryListOffsetsReturnsError) {
  const auto components = MakeValidEntryListComponents();
  const TrieData fb_buf = BuildEntryListTrieFbBuffer(
      components.trie_data.data(), /*include_trie_data=*/true,
      components.entries_data, /*include_entry_list_data=*/true, "",
      /*include_entry_list_offsets=*/false);
  const auto* fb = flatbuffers::GetRoot<EntryListTrieFb>(fb_buf.data().data());
  ASSERT_EQ(fb->entry_list_offsets(), nullptr);

  EXPECT_THAT(EntryListMapValueDecoder<TestFieldsDecoder>::From(
                  *fb, TestFieldsDecoder{SingleByteDecoder<char>{}}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(EntryListTrie<TestFieldsDecoder>::From(
                  *fb, TestFieldsDecoder{SingleByteDecoder<char>{}}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(EntryListTrieTest, FromFlatBufferCorruptTrieDataReturnsError) {
  const auto components = MakeValidEntryListComponents();
  const std::array<std::uint8_t, 64> corrupt_trie = [] {
    std::array<std::uint8_t, 64> buf{};
    buf.fill(0xAB);
    return buf;
  }();
  const TrieData fb_buf = BuildEntryListTrieFbBuffer(
      corrupt_trie, /*include_trie_data=*/true, components.entries_data,
      /*include_entry_list_data=*/true, components.list_offsets_data.data(),
      /*include_entry_list_offsets=*/true);
  const auto* fb = flatbuffers::GetRoot<EntryListTrieFb>(fb_buf.data().data());

  EXPECT_THAT(EntryListTrie<TestFieldsDecoder>::From(
                  *fb, TestFieldsDecoder{SingleByteDecoder<char>{}}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(EntryListTrieTest, FromFlatBufferMisalignedTrieDataReturnsError) {
  const auto components = MakeValidEntryListComponents();
  const TrieData fb_buf = BuildEntryListTrieFbBuffer(
      components.trie_data.data(), /*include_trie_data=*/true,
      components.entries_data, /*include_entry_list_data=*/true,
      components.list_offsets_data.data(), /*include_entry_list_offsets=*/true);

  // Shifting an 8-byte-aligned FlatBuffer by 4 bytes keeps 4-byte FlatBuffer
  // offset alignment valid while making `trie_data` 4-byte (non-8-byte)
  // aligned.
  const std::size_t size = fb_buf.data().size();
  std::vector<std::uint8_t> storage(size + 16, 0);
  const auto base_addr = reinterpret_cast<std::uintptr_t>(storage.data());
  const std::size_t aligned_offset = (8 - (base_addr % 8)) % 8;
  std::memcpy(storage.data() + aligned_offset + 4, fb_buf.data().data(), size);
  const auto* fb = flatbuffers::GetRoot<EntryListTrieFb>(storage.data() +
                                                         aligned_offset + 4);
  ASSERT_NE(fb->trie_data(), nullptr);
  ASSERT_NE(reinterpret_cast<std::uintptr_t>(fb->trie_data()->data()) % 8, 0);

#ifndef __ANDROID__
  EXPECT_THAT(EntryListTrie<TestFieldsDecoder>::From(
                  *fb, TestFieldsDecoder{SingleByteDecoder<char>{}}),
              StatusIs(absl::StatusCode::kInvalidArgument));
#else
  ABSL_ASSERT_OK_AND_ASSIGN(
      auto entry_list_trie,
      EntryListTrie<TestFieldsDecoder>::From(
          *fb, TestFieldsDecoder{SingleByteDecoder<char>{}}));
  EXPECT_EQ(entry_list_trie.size(), 3);
#endif
}

TEST(EntryListTrieTest, DecodeReturnsEmptyForOutOfBoundsAndMalformedEntries) {
  auto expect_empty = [](const auto& decoded) {
    EXPECT_EQ(decoded.begin(), decoded.end());
  };

  // Out-of-range trie IDs (e.g. from unvalidated Marisa rank tables).
  {
    const auto components = MakeValidEntryListComponents();
    ABSL_ASSERT_OK_AND_ASSIGN(
        auto decoder,
        EntryListMapValueDecoder<TestFieldsDecoder>::From(
            TestFieldsDecoder{SingleByteDecoder<char>{}},
            components.entries_data, components.list_offsets_data.data()));
    expect_empty(decoder.Decode(3));
    expect_empty(decoder.Decode(std::numeric_limits<std::uint32_t>::max()));
  }

  // Single sentinel offset (zero entries).
  {
    const auto offsets = BuildListOffsets({0});
    ABSL_ASSERT_OK_AND_ASSIGN(
        auto decoder,
        EntryListMapValueDecoder<TestFieldsDecoder>::From(
            TestFieldsDecoder{SingleByteDecoder<char>{}}, "", offsets.data()));
    expect_empty(decoder.Decode(0));
  }

  // Offset span extending past `data_` or starting past `data_`.
  {
    const auto offsets = BuildListOffsets({0, 10, 12});
    ABSL_ASSERT_OK_AND_ASSIGN(
        auto decoder, EntryListMapValueDecoder<TestFieldsDecoder>::From(
                          TestFieldsDecoder{SingleByteDecoder<char>{}}, "ab",
                          offsets.data()));
    expect_empty(decoder.Decode(0));
    expect_empty(decoder.Decode(1));
  }

  // De-duplicating reference targeting an out-of-range ID.
  {
    std::string entry;
    EncodeVarint32(&entry, 99);
    const auto offsets = BuildListOffsets({0, entry.size()});
    ABSL_ASSERT_OK_AND_ASSIGN(
        auto decoder, EntryListMapValueDecoder<TestFieldsDecoder>::From(
                          TestFieldsDecoder{SingleByteDecoder<char>{}}, entry,
                          offsets.data()));
    expect_empty(decoder.Decode(0));
  }

  // De-duplicating reference targeting an out-of-bounds span.
  {
    std::string entry;
    EncodeVarint32(&entry, 1);
    const auto offsets = BuildListOffsets({0, entry.size(), 100});
    ABSL_ASSERT_OK_AND_ASSIGN(
        auto decoder, EntryListMapValueDecoder<TestFieldsDecoder>::From(
                          TestFieldsDecoder{SingleByteDecoder<char>{}}, entry,
                          offsets.data()));
    expect_empty(decoder.Decode(0));
  }

  // Truncated leading varint32 (direct and via de-duplicating reference).
  {
    std::string data;
    EncodeVarint32(&data, 1);
    const std::size_t ref_end = data.size();
    data.push_back(static_cast<char>(0x80));
    const auto offsets = BuildListOffsets({0, ref_end, data.size()});
    ABSL_ASSERT_OK_AND_ASSIGN(
        auto decoder, EntryListMapValueDecoder<TestFieldsDecoder>::From(
                          TestFieldsDecoder{SingleByteDecoder<char>{}}, data,
                          offsets.data()));
    expect_empty(decoder.Decode(0));
    expect_empty(decoder.Decode(1));
  }

  // Self-referencing and chained de-duplicating references (including a target
  // whose single varint32 is 0, and a reference to an empty slice).
  {
    const auto offsets = BuildListOffsets({0, 1, 2, 3, 3});
    const std::string data("\x00\x02\x04", 3);
    ABSL_ASSERT_OK_AND_ASSIGN(
        auto decoder, EntryListMapValueDecoder<TestFieldsDecoder>::From(
                          TestFieldsDecoder{SingleByteDecoder<char>{}}, data,
                          offsets.data()));
    expect_empty(decoder.Decode(0));  // self-reference (0 -> 0)
    expect_empty(decoder.Decode(1));  // chained reference (1 -> 2 -> 4)
  }
  {
    const auto offsets = BuildListOffsets({0, 1, 2, 3, 3});
    const std::string data("\x01\x00\x03", 3);
    ABSL_ASSERT_OK_AND_ASSIGN(
        auto decoder, EntryListMapValueDecoder<TestFieldsDecoder>::From(
                          TestFieldsDecoder{SingleByteDecoder<char>{}}, data,
                          offsets.data()));
    expect_empty(decoder.Decode(0));  // chained reference with zero varint
    expect_empty(decoder.Decode(2));  // reference to empty slice
  }
}

}  // namespace
}  // namespace subako_nlp::hamlex
