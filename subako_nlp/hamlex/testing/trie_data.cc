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

#include "subako_nlp/hamlex/testing/trie_data.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <sstream>
#include <string>
#include <utility>

#include "absl/container/flat_hash_map.h"
#include "absl/strings/string_view.h"
#include "marisa/iostream.h"
#include "marisa/keyset.h"
#include "marisa/trie.h"

namespace subako_nlp::hamlex_testing {

TrieData BuildTrieData(std::initializer_list<absl::string_view> keys) {
  marisa::Keyset keyset;
  for (auto& key : keys) keyset.push_back(key);
  marisa::Trie trie;
  trie.build(keyset);
  std::ostringstream out;
  marisa::write(out, trie);
  return TrieData{out.str()};
}

TrieDataWithIdMapping BuildTrieDataWithIdMapping(
    std::initializer_list<absl::string_view> keys) {
  marisa::Keyset keyset;
  for (auto& key : keys) keyset.push_back(key);
  marisa::Trie trie;
  trie.build(keyset);
  absl::flat_hash_map<std::string, std::uint32_t> id_mapping;
  for (std::size_t i = 0; i < keyset.size(); ++i) {
    id_mapping.emplace(keyset[i].str(), keyset[i].id());
  }
  std::ostringstream out;
  marisa::write(out, trie);
  return TrieDataWithIdMapping{out.str(), std::move(id_mapping)};
}

}  // namespace subako_nlp::hamlex_testing
