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

#ifndef SUBAKO_NLP_HUFFMAN_BPE_BPE_H_
#define SUBAKO_NLP_HUFFMAN_BPE_BPE_H_

#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"

namespace subako_nlp {

// Given a list of string in `input`, segments the string with
// Byte-pair-encoding. https://en.wikipedia.org/wiki/Byte_pair_encoding.
//
// The idea of Byte-pair-encoding is to group frequent character sequence
// into a single symbol so longer and frequently-appearing symbols can be
// encoded in shorter bits. We assume that the tokenized sequence is encoded in
// Huffman encoder.
// `tokenized` store tokenized string, i.e., StrJoin(tokenized[i], "") ==
// input[i]. `merge_num` is the number of merge operation. The optimal merge_num
// is task dependent.
//
// `epoch_size` is the number of iterations after which the training algorithm
// keeps a percentage of the best-performing pairs. The optimal value is
// task-dependent.
absl::Status BpeTokenize(absl::Span<const std::string> input, int merge_num,
                         std::vector<std::vector<std::string>>* tokenized,
                         bool input_is_utf8 = true, unsigned epoch_size = 100);

// Encode the array of string in `input` with BPE and Huffman encoding.
// `encoded` stores the BPE+Huffman encoded string. Merge num parameter of BPE
// is automatically determined so that final data size is  minimized.
// `huffman_code_and_symbol_table` stores the huffman code/symbol table for
// decoding the string in `encoded`. This function is used to compress a
// static word list.
//
// Usage:
// auto input = { "foo", "bar", "buz", ... }  // list of words.
// std::vector<std::string> encoded;
// std::string code;
// /* encoded[i] stores the encoded string of input[i]. */
// CHECK_OK(BpeHuffmanEncode(input, &encoded, &code));
//
// const HuffmanDecoder decoder(code);
// string tmp;
// for (int i = 0; i < input.size(); ++i) {
//   CHECK_OK(decoder.Decode(encoded[i], &tmp);
//   CHECK_EQ(tmp, input[i])
// }
//
// `epoch_size` is the number of iterations after which the training algorithm
// keeps a percentage of the best-performing pairs. The optimal value is
// task-dependent.
absl::Status BpeHuffmanEncode(absl::Span<const std::string> input,
                              std::vector<std::string>* encoded,
                              std::string* huffman_code_and_symbol_table,
                              bool input_is_utf8 = true,
                              unsigned epoch_size = 100);

}  // namespace subako_nlp
#endif  // SUBAKO_NLP_HUFFMAN_BPE_BPE_H_
