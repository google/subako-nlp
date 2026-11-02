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

#ifndef SUBAKO_NLP_HAMLEX_DECODERS_TRIE_STRING_LIST_DECODER_H_
#define SUBAKO_NLP_HAMLEX_DECODERS_TRIE_STRING_LIST_DECODER_H_

#include <cstddef>
#include <iterator>
#include <string>
#include <utility>

#include "absl/strings/string_view.h"
#include "subako_nlp/hamlex/trie.h"
#include "subako_nlp/int_encoding/int_decode.h"

namespace subako_nlp::hamlex {

// Decodes a list of strings as their IDs in a trie.
class TrieStringListDecoder {
 public:
  class DecoderIteratorRange {
   public:
    class Iterator {
     public:
      using iterator_category = std::input_iterator_tag;
      using value_type = std::string;
      using pointer = const value_type*;
      using reference = const value_type&;
      using difference_type = std::ptrdiff_t;

      explicit Iterator(const Trie* trie, absl::string_view data)
          : trie_(trie), data_(data), it_(data_) {
        UpdateValue();
      }
      Iterator() : trie_(nullptr) {}

      reference operator*() const { return value_; }
      pointer operator->() const { return &value_; }
      Iterator& operator++() {
        ++it_;
        UpdateValue();
        return *this;
      }
      Iterator operator++(int) {
        Iterator result = *this;
        ++(*this);
        return result;
      }

      bool operator==(const Iterator& other) const { return it_ == other.it_; }
      bool operator!=(const Iterator& other) const { return !(*this == other); }

     private:
      void UpdateValue() { value_ = (*trie_)[*it_]; }
      const Trie* trie_;
      absl::string_view data_;
      Uint32ArrayWithSentinelBitIterator it_;
      std::string value_;
    };
    using value_type = Iterator::value_type;

    explicit DecoderIteratorRange(const Trie* trie, absl::string_view data,
                                  std::size_t size)
        : trie_(trie), data_(data), size_(size) {}

    Iterator begin() const { return Iterator(trie_, data_); }
    Iterator end() const { return Iterator(); }

    std::size_t size() const { return size_; }

   private:
    const Trie* trie_;
    absl::string_view data_;
    std::size_t size_;
  };
  using value_type = DecoderIteratorRange;

  explicit TrieStringListDecoder(Trie&& trie) : trie_(std::move(trie)) {}

  DecoderIteratorRange Decode(absl::string_view& data) const {
    const auto [size, end] = FindUint32ArrayWithSentinelBitSizeAndEnd(data);
    DecoderIteratorRange result{&trie_, data, size};
    data.remove_prefix(end);
    return result;
  }

 private:
  Trie trie_;
};

static_assert(
    std::input_iterator<TrieStringListDecoder::DecoderIteratorRange::Iterator>);

}  // namespace subako_nlp::hamlex

#endif  // SUBAKO_NLP_HAMLEX_DECODERS_TRIE_STRING_LIST_DECODER_H_
