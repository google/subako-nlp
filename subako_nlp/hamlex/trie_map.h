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

#ifndef SUBAKO_NLP_HAMLEX_TRIE_MAP_H_
#define SUBAKO_NLP_HAMLEX_TRIE_MAP_H_

#include <cstddef>
#include <iterator>
#include <optional>
#include <string>
#include <utility>

#include "absl/strings/string_view.h"
#include "subako_nlp/hamlex/trie.h"

namespace subako_nlp::hamlex {

// A generic associative container, where keys are strings (stored in a trie)
// and values can be anything decodable from the trie element ID.
//
// Note that values are not stored inline in the trie. Instead, the given
// `ValueDecoderT` provides values based on trie element ID.
//
// `ValueDecoderT` must be a moveable type with:
//
//  1. A `value_type` typename.
//  2. A `Decode` method with the following signature:
//
//         value_type Decode(std::uint32_t id) const;
template <typename ValueDecoderT>
class TrieMap {
 public:
  using key_type = absl::string_view;
  using mapped_type = typename ValueDecoderT::value_type;
  struct Value {
    absl::string_view key;
    mapped_type value;
  };
  using value_type = Value;

  class SearchResults;
  class Iterator {
   public:
    using iterator_category = std::forward_iterator_tag;
    using value_type = Value;
    using reference = value_type;
    using pointer = void;
    using difference_type = int;

    // End iterator.
    Iterator() = default;

    Iterator(const Iterator& other) = default;
    Iterator& operator=(const Iterator& other) = default;
    Iterator(Iterator&& other) noexcept = default;
    Iterator& operator=(Iterator&&) noexcept = default;

    value_type operator*() const {
      const auto [key, id] = *trie_iterator_;
      return Value{key, value_decoder_->Decode(id)};
    }

    Iterator& operator++() {
      ++trie_iterator_;
      return *this;
    }

    Iterator operator++(int) {
      Iterator copy = *this;
      ++(*this);
      return copy;
    }

    // only end iterators are considered equal.
    bool operator==(const Iterator& other) const {
      return trie_iterator_ == other.trie_iterator_;
    }

    [[maybe_unused]] bool operator!=(const Iterator& other) const {
      return !(*this == other);
    }

   private:
    Iterator(const ValueDecoderT* value_decoder, Trie::iterator&& trie_iterator)
        : value_decoder_(value_decoder),
          trie_iterator_(std::move(trie_iterator)) {}

    const ValueDecoderT* value_decoder_ = nullptr;
    Trie::iterator trie_iterator_;

    friend class SearchResults;
    friend class TrieMap<ValueDecoderT>;
  };

  using iterator = Iterator;
  using const_iterator = Iterator;

  // Trie search results iterator range.
  class SearchResults {
   public:
    using value_type = typename Iterator::value_type;
    using iterator = Iterator;
    using const_iterator = Iterator;

    explicit SearchResults(const ValueDecoderT* value_decoder,
                           Trie::Iterator&& trie_begin)
        : begin_(value_decoder, std::move(trie_begin)) {}

    Iterator begin() const { return begin_; }
    Iterator end() const { return Iterator{}; }

    // Returns true if the search results are empty, and false otherwise.
    bool empty() const { return begin() == end(); }

    // Counts the number of search results in O(n) time.
    std::size_t size() const { return std::distance(begin(), end()); }

   private:
    Iterator begin_;
  };

  TrieMap(Trie&& trie, ValueDecoderT&& value_decoder)
      : trie_(std::move(trie)), value_decoder_(std::move(value_decoder)) {}

  Iterator begin() const { return Iterator{&value_decoder_, trie_.begin()}; }
  Iterator end() const { return Iterator{}; }

  // Returns true if the trie map is empty, and false otherwise.
  bool empty() const { return trie_.empty(); }

  // Returns the number of keys in the trie map.
  size_t size() const { return trie_.size(); }

  // Looks up the value by key.
  std::optional<mapped_type> operator[](absl::string_view key) const {
    const Trie::Id id = trie_[key];
    if (id == Trie::kInvalidId) return std::nullopt;
    return value_decoder_.Decode(id);
  }

  // Looks up the value by ID.
  mapped_type operator[](Trie::Id id) const {
    return value_decoder_.Decode(id);
  }

  // Looks up the key by ID.
  std::string key(Trie::Id id) const { return trie_[id]; }

  bool contains(absl::string_view key) const { return trie_.contains(key); }

  const Trie& keys() const { return trie_; }

  // Returns key/values which are the prefix of `query`.
  SearchResults PrefixSearch(absl::string_view query) const {
    return SearchResults{&value_decoder_, trie_.PrefixSearch(query).begin()};
  }

  // Searches for values that begin with the given `query`.
  SearchResults PredictiveSearch(absl::string_view query) const {
    return SearchResults{&value_decoder_,
                         trie_.PredictiveSearch(query).begin()};
  }

  // Moveable but not copyable:
  TrieMap(const TrieMap&) = delete;
  TrieMap& operator=(const TrieMap&) = delete;
  TrieMap(TrieMap&& other) noexcept = default;
  TrieMap& operator=(TrieMap&&) noexcept = default;

 private:
  Trie trie_;
  ValueDecoderT value_decoder_;
};

}  // namespace subako_nlp::hamlex

#endif  // SUBAKO_NLP_HAMLEX_TRIE_MAP_H_
