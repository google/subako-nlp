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

#ifndef SUBAKO_NLP_HAMLEX_TRIE_H_
#define SUBAKO_NLP_HAMLEX_TRIE_H_

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <string>
#include <utility>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "flatbuffers/vector.h"
#include "marisa/agent.h"
#include "marisa/base.h"
#include "marisa/key.h"
#include "marisa/trie.h"
#include "subako_nlp/hamlex/marisa_trie_map.h"

namespace subako_nlp::hamlex {

// A trie of strings (without values associated with them).
class Trie {
  using MarisaSearchMethodPtr = bool (marisa::Trie::*)(marisa::Agent&) const;

 public:
  using Id = std::uint32_t;
  static constexpr Id kInvalidId = MARISA_INVALID_KEY_ID;

  // `Value` returned by iterators.
  // Incrementing the iterator invalidates `key`.
  struct Value {
    absl::string_view key;
    Id id;
  };

  class SearchResults;
  class Iterator {
   public:
    using iterator_category = std::forward_iterator_tag;
    using value_type = Value;
    using reference = value_type;
    using pointer = void;
    using difference_type = int;

    // End iterator.
    Iterator() : marisa_trie_(nullptr), next_fn_(nullptr) {}

    Iterator(const Iterator& other) = default;
    Iterator& operator=(const Iterator& other) = default;
    Iterator(Iterator&&) noexcept = default;
    Iterator& operator=(Iterator&&) noexcept = default;

    value_type operator*() const {
      DCHECK(!at_end());
      return {agent_.key().str(), static_cast<Id>(agent_.key().id())};
    }

    Iterator& operator++() {
      DCHECK(!at_end());
      if (!IncrementAgent()) {
        marisa_trie_ = nullptr;
        next_fn_ = nullptr;
      }
      return *this;
    }

    Iterator operator++(int) {
      Iterator copy = *this;
      ++(*this);
      return copy;
    }

    bool operator==(const Iterator& other) const {
      if (at_end() || other.at_end()) return at_end() == other.at_end();
      return agent_.key().id() == other.agent_.key().id();
    }

    [[maybe_unused]] bool operator!=(const Iterator& other) const {
      return !(*this == other);
    }

    bool at_end() const { return next_fn_ == nullptr; }

   private:
    // Requires: `trie`, `next_fn`, and `query` data must outlive this.
    Iterator(const marisa::Trie* trie, MarisaSearchMethodPtr next_fn,
             absl::string_view query)
        : marisa_trie_(trie), next_fn_(next_fn) {
      agent_.set_query(query);
      ++(*this);
    }

    bool IncrementAgent() { return (marisa_trie_->*next_fn_)(agent_); }

    const marisa::Trie* marisa_trie_;
    MarisaSearchMethodPtr next_fn_;
    marisa::Agent agent_;

    friend class SearchResults;
    friend class Trie;
  };

  // Trie search results iterator range.
  class SearchResults {
   public:
    using value_type = Iterator::value_type;
    using iterator = Iterator;
    using const_iterator = Iterator;

    // Requires: `trie`, `next_fn`, and `query` data must outlive this.
    explicit SearchResults(const marisa::Trie* marisa_trie,
                           MarisaSearchMethodPtr next_fn,
                           absl::string_view query)
        : begin_(marisa_trie, next_fn, query) {}

    Iterator begin() const { return begin_; }
    Iterator end() const { return Iterator{}; }

    // Returns true if the search results are empty, and false otherwise.
    bool empty() const { return begin() == end(); }

    // Counts the number of search results in O(n) time.
    std::size_t size() const { return std::distance(begin(), end()); }

   private:
    Iterator begin_;
  };

  using value_type = Iterator::value_type;
  using iterator = Iterator;
  using const_iterator = Iterator;

  // Validates `data` (non-empty and properly aligned) and maps it into a
  // `Trie`, catching any exceptions thrown by `marisa::Trie::map`.
  //
  // Note: This validates the header, section bounds, and config flags checked
  // by `marisa::Trie::map`; it does not deeply validate internal bitvector or
  // cache invariants against adversarial inputs.
  //
  // Complexity: O(num_trie_levels) time and O(num_trie_levels) extra space
  // (typically <= 5 levels, independent of key count); does not copy or scan
  // keys.
  //
  // Requires: `data` must outlive the returned `Trie`.
  static absl::StatusOr<Trie> From(absl::Span<const std::uint8_t> data) {
    absl::StatusOr<marisa::Trie> marisa_trie = MapMarisaTrie(data);
    if (!marisa_trie.ok()) return std::move(marisa_trie).status();
    return Trie(std::move(*marisa_trie));
  }

  // Validates `fb_vector` (non-null, non-empty, and properly aligned) and maps
  // it into a `Trie`, catching any exceptions thrown by `marisa::Trie::map`.
  //
  // Note: This validates the header, section bounds, and config flags checked
  // by `marisa::Trie::map`; it does not deeply validate internal bitvector or
  // cache invariants against adversarial inputs.
  //
  // Complexity: O(num_trie_levels) time and O(num_trie_levels) extra space
  // (typically <= 5 levels, independent of key count); does not copy or scan
  // keys.
  //
  // Requires: `fb_vector` must outlive the returned `Trie`.
  static absl::StatusOr<Trie> From(
      const flatbuffers::Vector<std::uint8_t>* fb_vector) {
    if (fb_vector == nullptr) {
      return absl::InvalidArgumentError("Trie FlatBuffer vector is null");
    }
    return From(absl::MakeSpan(fb_vector->data(), fb_vector->size()));
  }

  // Prefer `Trie::From(...)` to validate inputs and avoid uncaught exceptions
  // in `-fno-exceptions` builds.
  //
  // Requires:
  // 1. `data` must outlive the trie.
  // 2. `data.data()` must have at least `kRequiredMarisaTrieAlignment`-byte
  //    alignment.
  explicit Trie(absl::Span<const std::uint8_t> data) {
    DCHECK(reinterpret_cast<const std::uintptr_t>(data.data()) %
               kRequiredMarisaTrieAlignment ==
           0);
    marisa_trie_.map(reinterpret_cast<const char*>(data.data()), data.size());
  }

  // Prefer `Trie::From(...)` to validate inputs and avoid uncaught exceptions
  // in `-fno-exceptions` builds.
  //
  // Requires:
  // 1. `fb_vector` must not be null and must outlive the trie.
  // 2. `fb_vector->data()` must have at least `kRequiredMarisaTrieAlignment`-
  //    byte alignment.
  explicit Trie(const flatbuffers::Vector<std::uint8_t>* fb_vector)
      : Trie(absl::MakeSpan(fb_vector->data(), fb_vector->size())) {}

  Iterator begin() const {
    return Iterator{&marisa_trie_, &marisa::Trie::predictive_search,
                    /*query=*/""};
  }

  Iterator end() const { return Iterator{}; }

  // Returns true if the trie is empty, and false otherwise.
  bool empty() const { return marisa_trie_.empty(); }

  // Returns the number of keys in the trie.
  size_t size() const { return marisa_trie_.size(); }

  // Looks up the key by ID.
  // Requires: `id < size()`.
  std::string operator[](Id id) const {
    DCHECK(id < size());
    marisa::Agent agent;
    agent.set_query(id);
    marisa_trie_.reverse_lookup(agent);
    return std::string(agent.key().str());
  }

  // Looks up the ID of a key.
  // If the given key is not found, returns `kInvalidId`.
  Id operator[](absl::string_view key) const {
    marisa::Agent agent;
    agent.set_query(key);
    return marisa_trie_.lookup(agent) ? agent.key().id() : kInvalidId;
  }

  bool contains(absl::string_view key) const {
    marisa::Agent agent;
    agent.set_query(key);
    return marisa_trie_.lookup(agent);
  }

  // Returns key/values which are the prefix of `query`.
  SearchResults PrefixSearch(absl::string_view query) const {
    return SearchResults{&marisa_trie_, &marisa::Trie::common_prefix_search,
                         query};
  }

  // Searches for values that begin with the given `query`.
  SearchResults PredictiveSearch(absl::string_view query) const {
    return SearchResults{&marisa_trie_, &marisa::Trie::predictive_search,
                         query};
  }

  // Moveable but not copyable:
  Trie(const Trie&) = delete;
  Trie& operator=(const Trie&) = delete;
  Trie(Trie&& other) noexcept = default;
  Trie& operator=(Trie&&) noexcept = default;

 private:
  explicit Trie(marisa::Trie&& marisa_trie) noexcept
      : marisa_trie_(std::move(marisa_trie)) {}

  marisa::Trie marisa_trie_;

  template <typename ValueDecoderT>
  friend class TrieMap;
};

static_assert(std::forward_iterator<Trie::iterator>);

}  // namespace subako_nlp::hamlex

#endif  // SUBAKO_NLP_HAMLEX_TRIE_H_
