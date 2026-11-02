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

#include "subako_nlp/huffman_bpe/bpe.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "gloop/util/hash/farmhash.h"
#include "gloop/util/status/ret_check.h"
#include "subako_nlp/huffman_bpe/huffman_code.h"
#include "subako_nlp/unicode/utf8_decode.h"
#include "subako_nlp/unicode/utf8_encode.h"

namespace subako_nlp {
namespace {

template <typename SymbolType>
class BpeTrainer {
 public:
  absl::Status Train(absl::Span<const std::string> input, int num_merge,
                     unsigned epoch_size,
                     std::vector<std::vector<std::string>>* tokenized);

 private:
  struct Symbol {
    const Symbol* left = nullptr;   // left symbol in bigram
    const Symbol* right = nullptr;  // right symbol in bigram
    std::vector<SymbolType> chars;  // all flattened character sequence
    std::uint64_t fp = 0;           // fingerprint of this symbol.
    std::uint64_t freq = 0;         // frequency of this symbol.

    // Position list. Use set so that we can keep the order of occurrence.
    // See EncodePos/DecodePos.
    absl::btree_set<std::uint64_t> positions;

    bool IsBigram() const { return left != nullptr && right != nullptr; }

    std::string ToString() const {
      if constexpr (std::is_same_v<SymbolType, char32_t>) {
        return UnsafeEncodeUtf8(absl::MakeSpan(chars));
      } else {
        return std::string(chars.data(), chars.size());
      }
    }
  };

  struct Position {
    int sid;    // sentence id
    int left;   // left symbol index
    int right;  // right symbol index
  };

  // Encodes sid, left and right bigram index into std::uint64_t.
  // Encoded value keeps the order of sid, left and right.
  static std::uint64_t EncodePos(int sid, int l, int r) {
    CHECK_GE(l, 0);
    CHECK_GE(r, 0);
    CHECK_LE(l, std::numeric_limits<std::uint16_t>::max());
    CHECK_LE(r, std::numeric_limits<std::uint16_t>::max());
    const std::uint64_t n =
        (static_cast<std::uint64_t>(sid) << 32 | (l << 16 | r));
    return n;
  }

  // Decodes sid, left and right bigram index from std::uint64_t.
  static Position DecodePos(std::uint64_t n) {
    Position p;
    p.sid = n >> 32;
    p.left = (n >> 16) & 0xffff;
    p.right = n & 0xffff;
    return p;
  }

  // Gets unary (character) symbol from the char code `c`.
  Symbol* GetCharSymbol(SymbolType c) {
    const auto it = symbols_cache_.find(c);
    if (it != symbols_cache_.end()) return it->second;
    auto sym = std::make_unique<Symbol>();
    Symbol* s = sym.get();
    allocated_.emplace_back(std::move(sym));
    s->fp = c;
    s->chars.push_back(c);
    s->freq = 1;
    symbols_cache_[s->fp] = s;
    return s;
  }

  // Gets bigram symbol from `left` and `right`.
  Symbol* GetPairSymbol(const Symbol* left, const Symbol* right) {
    if (left == nullptr || right == nullptr) return nullptr;

    const std::uint64_t fp =
        farmhash::farmhashna::HashLen16(left->fp, right->fp);
    const auto it = symbols_cache_.find(fp);
    if (it != symbols_cache_.end()) return it->second;

    CHECK(!left->chars.empty());
    CHECK(!right->chars.empty());
    std::vector<SymbolType> ut;
    ut.reserve(left->chars.size() + right->chars.size());
    for (const char32_t c : left->chars) ut.push_back(c);
    for (const char32_t c : right->chars) ut.push_back(c);

    auto sym = std::make_unique<Symbol>();
    Symbol* s = sym.get();
    allocated_.emplace_back(std::move(sym));
    s->fp = fp;
    s->left = left;
    s->right = right;
    s->chars = std::move(ut);
    symbols_cache_[s->fp] = s;
    return s;
  }

  void ComputeFreq(Symbol* symbol) const {
    // if freq == 0, re-computation is required.
    if (symbol->freq > 0) return;

    // Avoids double-count. ("AAA" => only count the first "AA").
    Position prev_pos = {-1, 0};
    CHECK_EQ(0, symbol->freq);
    for (auto it = symbol->positions.begin(); it != symbol->positions.end();) {
      const Position pos = DecodePos(*it);
      // There are two same bigrams in "AAA", [AA] [AA], and we want to
      // remove the second one to avoid double counts.
      // If the right symbol in the first bigram and the left symbol in the
      // second bigram have the same position, (pos.left == prev_pos.right),
      // duplicated bigram exist.
      // Also, symbols_[sid][left] and symbols_[sid]right] must store
      // the same symbols in symbol->left and symbols->right.
      if ((pos.sid == prev_pos.sid && pos.left == prev_pos.right) ||
          symbol->left != symbols_[pos.sid][pos.left] ||
          symbol->right != symbols_[pos.sid][pos.right]) {
        it = symbol->positions.erase(it);
        // Initializes prev_pos.
        // In "AAAA", the last "AA" can be counted.
        prev_pos = {-1, 0};
      } else {
        symbol->freq++;
        prev_pos = pos;
        ++it;
      }
    }
  }

  int GetNextIndex(int sid, int index) const {
    for (size_t i = index + 1; i < symbols_[sid].size(); ++i) {
      if (symbols_[sid][i] == nullptr) continue;
      return i;
    }
    return -1;
  }

  int GetPrevIndex(int sid, int index) const {
    for (int i = index - 1; i >= 0; --i) {
      if (symbols_[sid][i] == nullptr) continue;
      return i;
    }
    return -1;
  }

  void AddNewPair(int sid, int left, int right) {
    if (left == -1 || right == -1) return;
    auto* symbol = GetPairSymbol(symbols_[sid][left], symbols_[sid][right]);
    if (symbol != nullptr) {
      active_symbols_.insert(symbol);
      symbol->positions.insert(EncodePos(sid, left, right));
    }
  }

  void ResetFreq(int sid, int left, int right, const Symbol* best) {
    if (left == -1 || right == -1) return;
    auto* symbol = GetPairSymbol(symbols_[sid][left], symbols_[sid][right]);
    if (symbol != nullptr && symbol != best) {
      symbol->freq = 0;
    }
  }

  void UpdateActiveSymbols() {
    std::vector<Symbol*> symbols;
    for (auto& it : symbols_cache_) {
      Symbol* symbol = it.second;
      if (symbol->IsBigram()) {
        ComputeFreq(symbol);
        symbols.push_back(symbol);
      }
    }

    // At least kMinActiveSymbolsSize symbols must be in |active_symbols_|.
    constexpr int kMinActiveSymbolsSize = 1000;

    // Keeps top 5% frequent symbols.
    constexpr float kTopFrequentRatio = 0.05;
    const int size =
        std::min<int>(std::max<int>(kMinActiveSymbolsSize,
                                    symbols_cache_.size() * kTopFrequentRatio),
                      symbols.size());

    std::partial_sort(
        symbols.begin(), symbols.begin() + size, symbols.end(),
        [](Symbol* s1, Symbol* s2) { return s1->freq > s2->freq; });
    if (!symbols.empty()) {
      VLOG(1) << "Updating active symbols. max_freq=" << symbols[0]->freq
              << " min_freq=" << symbols[size - 1]->freq;
    }

    active_symbols_.clear();
    active_symbols_.insert(symbols.begin(), symbols.begin() + size);
  }

  void Tokenize(std::vector<std::vector<std::string>>* tokenized) const {
    tokenized->resize(symbols_.size());
    for (int i = 0; i < symbols_.size(); ++i) {
      (*tokenized)[i].clear();
      for (const auto* s : symbols_[i])
        if (s) (*tokenized)[i].push_back(s->ToString());
    }
  }

  std::uint32_t GetSizeWithHuffmanEncode() const {
    std::vector<std::vector<std::string>> tokenized;
    Tokenize(&tokenized);

    absl::btree_map<std::string, int> counts;
    for (const auto& s : tokenized)
      for (const auto& w : s) counts[w]++;

    std::string huffman_serialized;
    CHECK_OK(BuildHuffmanCode(counts, &huffman_serialized));

    const HuffmanEncoder encoder(huffman_serialized);
    std::string output, encoded;
    for (const auto& s : tokenized) {
      CHECK_OK(encoder.Encode(s, &encoded));
      absl::StrAppend(&output, encoded);
    }

    return output.size() + huffman_serialized.size();
  }

  // All unique symbols. Key is a fingerprint of Symbol.
  absl::flat_hash_map<std::uint64_t, Symbol*> symbols_cache_;

  // Set of symbols from which we find the best symbol in each iteration.
  absl::flat_hash_set<Symbol*> active_symbols_;

  // Stores symbols allocated in heap so that we can delete them at once.
  std::vector<std::unique_ptr<Symbol>> allocated_;

  // Symbols. i-th symbol in the sid-th word is stored at symbols_[sid][i].
  std::vector<std::vector<Symbol*>> symbols_;
};

template <typename SymbolType>
absl::Status BpeTrainer<SymbolType>::Train(
    absl::Span<const std::string> input, int num_merge, unsigned epoch_size,
    std::vector<std::vector<std::string>>* tokenized) {
  RET_CHECK(tokenized);

  // Initializes symbols_. symbols_[sid][i] stores an unary symbol.
  symbols_.resize(input.size());

  for (int i = 0; i < input.size(); ++i) {
    auto& symbols = symbols_[i];
    if constexpr (std::is_same_v<SymbolType, char32_t>) {
      absl::string_view remaining = input[i];
      while (!remaining.empty()) {
        ABSL_ASSIGN_OR_RETURN(const char32_t cp,
                              ConsumeFirstUtf8CodePoint(&remaining));
        symbols.push_back(GetCharSymbol(cp));
      }
    } else {
      for (const char c : input[i]) {
        symbols.push_back(GetCharSymbol(c));
      }
    }
    RET_CHECK_LT(symbols.size(), std::numeric_limits<std::uint16_t>::max());
  }

  // Makes all bigram symbols.
  for (int sid = 0; sid < symbols_.size(); ++sid)
    for (int i = 1; i < symbols_[sid].size(); ++i) AddNewPair(sid, i - 1, i);

  // We may see duplicated pieces that are extracted with different path.
  // In real segmentation phase, we can consider them as one symbol.
  // e.g., "aaa" => "aa" + "a" or "a" + "aa".
  absl::flat_hash_set<std::string> dup;

  std::uint32_t best_size = std::numeric_limits<std::uint32_t>::max();
  std::uint32_t kBestTolerantEpoch = 5;
  int converge = 0;
  std::vector<std::vector<std::string>> best_tokenized;

  // Main loop.
  for (unsigned num = 0;; ++num) {
    if (num % epoch_size == 0) {
      UpdateActiveSymbols();
    }

    if (num_merge >= 0) {
      if (num == num_merge) {
        Tokenize(tokenized);
        break;
      }
    } else {
      if (num % epoch_size == 0) {
        const std::uint32_t size = GetSizeWithHuffmanEncode();
        VLOG(1) << "Encoded size: " << size << " best_size:" << best_size
                << " num_merge=" << num;
        if (size < best_size) {
          best_size = size;
          Tokenize(&best_tokenized);
        } else {
          if (++converge == kBestTolerantEpoch) {
            *tokenized = best_tokenized;
            break;
          }
        }
      }
    }

    // Scanning active symbols, finds the best_symbol with highest freq.
    Symbol* best_symbol = nullptr;
    for (auto& it : active_symbols_) {
      Symbol* symbol = it;
      ComputeFreq(symbol);
      // If the frequency is the same, take longer symbol.
      // if the length is the same, use lexicographical comparison
      if (best_symbol == nullptr ||
          (symbol->freq > best_symbol->freq ||
           (symbol->freq == best_symbol->freq &&
            (symbol->chars.size() > best_symbol->chars.size() ||
             (symbol->chars.size() == best_symbol->chars.size() &&
              symbol->ToString() < best_symbol->ToString()))))) {
        best_symbol = symbol;
      }
    }

    if (best_symbol == nullptr) {
      LOG(WARNING) << "No valid symbol found";
      Tokenize(tokenized);
      break;
    }

    if (!dup.insert(best_symbol->ToString()).second) {
      // Removes best_symbol so it is not selected again.
      symbols_cache_.erase(best_symbol->fp);
      active_symbols_.erase(best_symbol);
      continue;
    }

    // Add new bigrams which are created after symbol replacement.
    // We do not need to scan all characters, but scan the neighbors in
    // best_symbol.
    for (const std::uint64_t& encoded_pos : best_symbol->positions) {
      const Position pos = DecodePos(encoded_pos);

      // left index might be NULL (set in the previous iteration)
      // when left_symbol == right_symbol.
      if (symbols_[pos.sid][pos.left] == nullptr) continue;

      // We have three bigrams [prev, left], [left, right], [right, next],
      // which are affected with this symbol replacement.
      const int next = GetNextIndex(pos.sid, pos.right);
      const int prev = GetPrevIndex(pos.sid, pos.left);

      // Resets the frequencies of bigrams [prev, left] and [right, next].
      ResetFreq(pos.sid, prev, pos.left, best_symbol);
      ResetFreq(pos.sid, pos.right, next, best_symbol);

      // Merges two symbols.
      symbols_[pos.sid][pos.left] = best_symbol;
      symbols_[pos.sid][pos.right] = nullptr;

      // Makes new symbol bigrams [prev, left] and [left, next].
      AddNewPair(pos.sid, prev, pos.left);
      AddNewPair(pos.sid, pos.left, next);
    }

    // Removes best_symbol so it is not selected again.
    symbols_cache_.erase(best_symbol->fp);
    active_symbols_.erase(best_symbol);
  }  // end of main loop

  std::size_t input_size = 0;
  for (int i = 0; i < input.size(); ++i) {
    input_size += input[i].size();
    RET_CHECK_EQ(input[i], absl::StrJoin((*tokenized)[i], ""));
  }

  LOG(INFO) << "size: " << input_size << " encoded_size: " << best_size
            << " epoch_size=" << epoch_size;

  return absl::OkStatus();
}
}  // namespace

absl::Status BpeTokenize(absl::Span<const std::string> input, int merge_num,
                         std::vector<std::vector<std::string>>* tokenized,
                         bool input_is_utf8, unsigned epoch_size) {
  if (input_is_utf8) {
    BpeTrainer<char32_t> trainer;
    return trainer.Train(input, merge_num, epoch_size, tokenized);
  } else {
    BpeTrainer<char> trainer;
    return trainer.Train(input, merge_num, epoch_size, tokenized);
  }
}

absl::Status BpeHuffmanEncode(absl::Span<const std::string> input,
                              std::vector<std::string>* encoded,
                              std::string* huffman_code_and_symbol_table,
                              bool input_is_utf8, unsigned epoch_size) {
  std::vector<std::vector<std::string>> tokenized;
  if (input_is_utf8) {
    BpeTrainer<char32_t> trainer;
    ABSL_RETURN_IF_ERROR(trainer.Train(input, -1, epoch_size, &tokenized));
  } else {
    BpeTrainer<char> trainer;
    ABSL_RETURN_IF_ERROR(trainer.Train(input, -1, epoch_size, &tokenized));
  }

  absl::btree_map<std::string, int> counts;
  for (const auto& s : tokenized)
    for (const auto& w : s) counts[w]++;
  ABSL_RETURN_IF_ERROR(BuildHuffmanCode(counts, huffman_code_and_symbol_table));

  const HuffmanEncoder encoder(*huffman_code_and_symbol_table);
  ABSL_RETURN_IF_ERROR(encoder.status());

  encoded->resize(input.size());
  for (int i = 0; i < input.size(); ++i) {
    RET_CHECK_EQ(input[i], absl::StrJoin(tokenized[i], ""));
    ABSL_RETURN_IF_ERROR(encoder.Encode(tokenized[i], &(*encoded)[i]));
  }

  return absl::OkStatus();
}

}  // namespace subako_nlp
