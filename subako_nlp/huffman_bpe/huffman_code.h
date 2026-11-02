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

#ifndef SUBAKO_NLP_HUFFMAN_BPE_HUFFMAN_CODE_H_
#define SUBAKO_NLP_HUFFMAN_BPE_HUFFMAN_CODE_H_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "gloop/util/coding/huffcoding.h"
#include "gloop/util/coding/tablecoding.h"

namespace subako_nlp {

// Builds Huffman code and symbol table from `symbols` that is a map from
// literal symbol to its frequency. Frequent symbols will have shorter code.
// Huffman code and symbol table are stored in `serialized`.
absl::Status BuildHuffmanCode(const absl::btree_map<std::string, int>& symbols,
                              std::string* serialized);

class HuffmanEncoder {
 public:
  // Initialize HuffmanEncoder from `serialized`.
  // This class doesn't have the ownership of `serialized`.
  explicit HuffmanEncoder(absl::string_view serialized);
  HuffmanEncoder() = delete;

  absl::Status status() const { return status_; }

  // Encode `symbols`. Member of symbols must be in the symbol table passed
  // to BuildHuffmanCode.
  absl::Status Encode(absl::Span<const std::string> symbols,
                      std::string* encoded) const;

  // Encode up to 2^16 different symbols.
  static constexpr uint32_t kMaxLength = 16;

 private:
  absl::Status status_;
  std::unique_ptr<TableEncoder> encoder_;
  absl::flat_hash_map<absl::string_view, int> symbols2id_;
};

class HuffmanDecoder {
 public:
  // Initialize HuffmanDecoder from `serialized`.
  // This class doesn't have the ownership of `serialized`.
  explicit HuffmanDecoder(absl::string_view serialized);
  HuffmanDecoder() = delete;

  absl::Status status() const { return status_; }

  // Decode `encoded`.
  absl::Status Decode(absl::string_view encoded, std::string* decoded) const;

 private:
  absl::Status status_;
  std::unique_ptr<TableDecoder<HuffmanEncoder::kMaxLength>> decoder_;
  std::vector<absl::string_view> symbols_;
};

}  // namespace subako_nlp
#endif  // SUBAKO_NLP_HUFFMAN_BPE_HUFFMAN_CODE_H_
