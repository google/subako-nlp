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

#include "subako_nlp/hamlex/builder/trie_builder.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "flatbuffers/vector.h"
#include "gloop/strings/ostringstream.h"
#include "marisa/iostream.h"
#include "marisa/keyset.h"
#include "marisa/trie.h"
#include "subako_nlp/hamlex/builder/aligned_data.h"

namespace subako_nlp::hamlex {

namespace {

template <typename StringT>
static TrieBuilderResult BuildWithSmallestsOptionsImpl(
    absl::Span<const StringT> keys, absl::Span<const int> option_sets) {
  std::vector<hamlex::TrieBuilderResult> results;
  std::size_t best = 0;
  std::size_t best_size = std::numeric_limits<std::size_t>::max();
  for (std::size_t i = 0; i < option_sets.size(); ++i) {
    hamlex::TrieBuilder builder{option_sets[i]};
    for (const absl::string_view key : keys) builder.Add(key);
    results.push_back(std::move(builder).Build());
    const std::size_t size = results.back().data().size();
    if (size < best_size) {
      best_size = size;
      best = i;
    }
  }
  return std::move(results[best]);
}

}  // namespace

flatbuffers::Offset<flatbuffers::Vector<uint8_t>>
TrieBuilderResult::ToFlatBuffer(flatbuffers::FlatBufferBuilder& fbb) const {
  fbb.ForceVectorAlignment(data().size(), sizeof(std::uint8_t), 8);
  return fbb.CreateVector(reinterpret_cast<const std::uint8_t*>(data().data()),
                          data().size());
}

size_t TrieBuilderResult::unique_size() const {
  marisa::Trie trie;
  trie.build(*keyset_);
  return trie.size();
}

TrieBuilderResult TrieBuilder::Build() && {
  marisa::Trie trie;
  marisa::Keyset& keyset = *keyset_;
  trie.build(keyset, options_);
  std::string trie_data;
  strings::OStringStream out{&trie_data};
  marisa::write(out, trie);
  return TrieBuilderResult{
      AlignedData<TrieBuilderResult::kAlignment>(trie_data),
      std::move(keyset_)};
}

TrieBuilderResult TrieBuilder::BuildWithSmallestsOptions(
    absl::Span<const absl::string_view> keys,
    absl::Span<const int> option_sets) {
  return BuildWithSmallestsOptionsImpl(keys, option_sets);
}
TrieBuilderResult TrieBuilder::BuildWithSmallestsOptions(
    absl::Span<const std::string> keys, absl::Span<const int> option_sets) {
  return BuildWithSmallestsOptionsImpl(keys, option_sets);
}

}  // namespace subako_nlp::hamlex
