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

#include "subako_nlp/huffman_bpe/huffman_code.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "gloop/util/coding/bitcoding.h"
#include "gloop/util/coding/coder.h"
#include "gloop/util/coding/huffcoding.h"
#include "gloop/util/coding/tablecoding.h"
#include "gloop/util/status/ret_check.h"
#include "subako_nlp/int_encoding/int_decode.h"
#include "subako_nlp/int_encoding/int_encode.h"

namespace subako_nlp {
namespace {

// Reimplements HuffmanCode::Restore as the original implementation uses
// a checksum that does not work on Android. We simply skip to check
// the checksum,
HuffmanCode* RestoreInternal(const char* buffer, int size, int* consumed) {
  Decoder d(buffer, size);
  if (d.avail() < 12) return nullptr;
  static constexpr uint32_t kMagicNumber = 0x7af663fbu;
  if (d.get32() != kMagicNumber) return nullptr;
  const int num = d.get32();
  if (num < 0) return nullptr;
  if (d.avail() < num + 4) return nullptr;
  int* len = new int[num];
  for (int i = 0; i < num; i++) {
    len[i] = d.get8();
    if (len[i] > 27) return nullptr;
  }
  d.skip(4);  // skip checksum.

  struct HuffmanCodeTmp {
    int num;
    int* length;
  };

  HuffmanCodeTmp* c = new HuffmanCodeTmp;
  c->num = num;
  c->length = len;
  *consumed = static_cast<int>(d.pos());

  return reinterpret_cast<HuffmanCode*>(c);
}

absl::Status DeserializeSymbols(absl::string_view serialized,
                                std::uint32_t expected_size,
                                std::vector<absl::string_view>* symbols) {
  constexpr auto parse32 = [](absl::string_view* data, std::uint32_t* result) {
    DecodeVarint32(data, result);
  };

  std::uint32_t sym_size = 0;
  parse32(&serialized, &sym_size);
  RET_CHECK_EQ(sym_size, expected_size);
  symbols->resize(expected_size);

  for (int i = 0; i < sym_size; ++i) {
    std::uint32_t size = 0;
    parse32(&serialized, &size);
    RET_CHECK_GE(serialized.size(), size);
    (*symbols)[i] = serialized.substr(0, size);
    serialized.remove_prefix(size);
  }

  RET_CHECK(serialized.empty());

  return absl::OkStatus();
}
}  // namespace

absl::Status BuildHuffmanCode(const absl::btree_map<std::string, int>& symbols,
                              std::string* serialized) {
  RET_CHECK(!symbols.empty());

  std::vector<int> counts;
  counts.reserve(symbols.size() + 1);
  counts.push_back(0);  //  reserve counts for sentinel.

  int max_freq = 0;
  for (const auto& it : symbols) {
    max_freq = std::max(max_freq, it.second);
    counts.push_back(it.second);
  }
  counts[0] = max_freq + 1;  // sentinel has the highest freq.

  std::unique_ptr<HuffmanCode> code(HuffmanCode::Create(
      counts.data(), counts.size(), HuffmanEncoder::kMaxLength));

  std::vector<char> huffman_code_out;
  code->Save(&huffman_code_out);

  serialized->assign(huffman_code_out.data(), huffman_code_out.size());

  // Encode symbols as follows
  // |size|sym[0].size|sym[0].data()|sym[1].size()|sym[1].data()|...
  // size is encoded as Varint32.
  constexpr auto encode32 = [](std::uint32_t v, std::string* output) {
    EncodeVarint32(output, v);
  };

  encode32(symbols.size(), serialized);
  for (const auto& it : symbols) {
    encode32(it.first.size(), serialized);
    serialized->append(it.first.data(), it.first.size());
  }

  return absl::OkStatus();
}

HuffmanEncoder::HuffmanEncoder(absl::string_view serialized) {
  int consumed = 0;

  std::unique_ptr<HuffmanCode> code(
      RestoreInternal(serialized.data(), serialized.size(), &consumed));
  if (code == nullptr) {
    status_ = absl::InternalError("Failed to initialize HuffmanCode");
    return;
  }

  encoder_ = std::make_unique<TableEncoder>();
  code->InitializeEncoder(encoder_.get());

  serialized.remove_prefix(consumed);

  std::vector<absl::string_view> symbols;
  status_ = DeserializeSymbols(serialized, encoder_->MaxSymbol(), &symbols);

  if (status_.ok()) {
    for (int i = 0; i < symbols.size(); ++i)
      symbols2id_.emplace(symbols[i], i + 1);
  }
}

absl::Status HuffmanEncoder::Encode(absl::Span<const std::string> symbols,
                                    std::string* encoded) const {
  ABSL_RETURN_IF_ERROR(status_);

  // 8byte * symbols.size() is enough to encode the symbols.
  encoded->resize((symbols.size() + 1) * 8);

  BitEncoder be(encoded->data(), encoded->size());

  for (const auto& sym : symbols) {
    const auto it = symbols2id_.find(sym);
    RET_CHECK(it != symbols2id_.end());
    encoder_->PutSymbol(&be, it->second);
  }
  encoder_->PutSymbol(&be, 0);  // encode sentinel.
  be.Flush(0);
  encoded->resize(be.Bits() / 8);

  return absl::OkStatus();
}

HuffmanDecoder::HuffmanDecoder(absl::string_view serialized) {
  int consumed = 0;

  std::unique_ptr<HuffmanCode> code(
      RestoreInternal(serialized.data(), serialized.size(), &consumed));
  if (code == nullptr) {
    status_ = absl::InternalError("Failed to initialize HuffmanCode");
    return;
  }

  TableEncoder encoder;
  code->InitializeEncoder(&encoder);

  decoder_ = std::make_unique<TableDecoder<HuffmanEncoder::kMaxLength>>();
  status_ = decoder_->TryInitializeFromEncoder(&encoder);
  if (!status_.ok()) return;

  serialized.remove_prefix(consumed);
  status_ = DeserializeSymbols(serialized, encoder.MaxSymbol(), &symbols_);
}

absl::Status HuffmanDecoder::Decode(absl::string_view encoded,
                                    std::string* decoded) const {
  ABSL_RETURN_IF_ERROR(status_);

  BitDecoder bd(encoded.data(), encoded.size());
  decoded->clear();

  while (true) {
    const auto id = decoder_->GetSymbol(&bd);
    RET_CHECK_NE(id, -1);
    if (id == 0) break;
    absl::StrAppend(decoded, symbols_[id - 1]);
  }

  return absl::OkStatus();
}

}  // namespace subako_nlp
