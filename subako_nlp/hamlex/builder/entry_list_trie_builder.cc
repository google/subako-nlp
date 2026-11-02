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

#include "subako_nlp/hamlex/builder/entry_list_trie_builder.h"

#include <cstdint>

#include "flatbuffers/buffer.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "flatbuffers/vector.h"
#include "subako_nlp/hamlex/entry_list_trie.lite.fbs.h"

namespace subako_nlp::hamlex {

flatbuffers::Offset<EntryListTrieFb> EntryListTrieBuilderResult::ToFlatBuffer(
    flatbuffers::FlatBufferBuilder& fbb) const {
  const flatbuffers::Offset<flatbuffers::Vector<uint8_t>> trie_data_fb =
      trie_builder_result_->ToFlatBuffer(fbb);

  const flatbuffers::Offset<flatbuffers::Vector<uint8_t>> entry_list_data_fb =
      fbb.CreateVector(
          reinterpret_cast<const std::uint8_t*>(entry_list_data().data()),
          entry_list_data().size());

  return CreateEntryListTrieFb(fbb, trie_data_fb, entry_list_data_fb,
                               entry_list_offsets_.ToFlatBuffer(fbb));
}

}  // namespace subako_nlp::hamlex
