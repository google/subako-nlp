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

#include "subako_nlp/maxent/maxent_classifier_debug_data.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "flatbuffers/flatbuffers.h"
#include "flatbuffers/string.h"
#include "flatbuffers/vector.h"
#include "gloop/util/coding/elias_fano/coding.h"
#include "gloop/util/coding/elias_fano/options.h"
#include "gloop/util/status/ret_check.h"
#include "subako_nlp/flatbuffers/flatbuffers_build.h"
#include "subako_nlp/huffman_bpe/bpe.h"
#include "subako_nlp/huffman_bpe/huffman_code.h"
#include "subako_nlp/huffman_bpe/shared_substrings_builder.h"
#include "subako_nlp/int_encoding/int_decode.h"
#include "subako_nlp/int_encoding/int_encode.h"
#include "subako_nlp/maxent/maxent_classifier_debug_data.lite.fbs.h"
#include "subako_nlp/maxent/maxent_feature.h"

namespace subako_nlp {

namespace {

// Strings data with optional BPE+huffman encoding and substring sharing.
class StringsData {
 public:
  struct SubstringLocation {
    uint32_t offset;
    uint32_t size;
  };

  std::optional<SubstringLocation> Get(absl::string_view str) const {
    str = GetMaybeEncoded(str);
    const std::optional<uint32_t> offset_opt = feature_cache_.Get(str);
    if (!offset_opt.has_value()) return std::nullopt;
    return SubstringLocation{*offset_opt, static_cast<uint32_t>(str.size())};
  }

  absl::string_view GetMaybeEncoded(absl::string_view str) const {
    if (is_bpe_huffman_encoded_) return to_encoded_.at(str);
    return str;
  }

  absl::string_view huffman_code() const { return huffman_code_; }
  absl::string_view feature_cache_data() const { return *feature_cache_data_; }

  static absl::StatusOr<StringsData> Build(std::vector<std::string>&& strings,
                                           bool encode_bpe_huffman);

 private:
  static constexpr int kMaxPrefixLen = 9;

  explicit StringsData(bool is_bpe_huffman_encoded)
      : is_bpe_huffman_encoded_(is_bpe_huffman_encoded),
        feature_cache_data_(std::make_unique<std::string>()),
        feature_cache_(/*max_prefix_len=*/kMaxPrefixLen,
                       feature_cache_data_.get()) {}

  bool is_bpe_huffman_encoded_;
  std::string huffman_code_;
  absl::flat_hash_map<std::string, std::string> to_encoded_;

  // unique_ptr for pointer stability on move (small strings are stored inline).
  std::unique_ptr<std::string> feature_cache_data_;

  SharedSubstringsBuilder feature_cache_;
};

absl::StatusOr<StringsData> StringsData::Build(
    std::vector<std::string>&& strings, bool encode_bpe_huffman) {
  if (strings.empty()) encode_bpe_huffman = false;
  StringsData result(encode_bpe_huffman);

  // Initializes SharedSubstringsBuilder by feeding longer strings first.
  // Longer strings will more likely be reused by shorter strings.
  constexpr auto compare = [](absl::string_view lhs, absl::string_view rhs) {
    return (lhs.size() > rhs.size() || (lhs.size() == rhs.size() && lhs < rhs));
  };

  absl::c_sort(strings, compare);
  if (encode_bpe_huffman) {
    std::vector<std::string> compressed_strings;
    ABSL_RETURN_IF_ERROR(
        BpeHuffmanEncode(strings, &compressed_strings, &result.huffman_code_));
    RET_CHECK_EQ(strings.size(), compressed_strings.size());
    for (int i = 0; i < strings.size(); ++i)
      result.to_encoded_[strings[i]] = compressed_strings[i];
    absl::c_sort(compressed_strings, compare);
    for (const std::string& s : compressed_strings)
      result.feature_cache_.Add(s);
  } else {
    for (const std::string& s : strings) result.feature_cache_.Add(s);
  }
  return result;
}

// Implementation of `str->string_view()` for Abseil string views.
absl::string_view FbStrView(const flatbuffers::String* str) {
  return absl::string_view(str->c_str(), str->size());
}

absl::Span<const char> AsCharSpan(const flatbuffers::Vector<std::uint8_t>* v) {
  return absl::MakeSpan(reinterpret_cast<const char*>(v->data()), v->size());
}

absl::Status DecodeMaxEntFeatureAndClassIndex(
    std::size_t num_classes,
    const flatbuffers::Vector<flatbuffers::Offset<flatbuffers::String>>&
        feature_types,
    absl::string_view feature_value_data,
    const HuffmanDecoder* feature_value_decoder,
    std::vector<uint32_t>& type_indices_buf, absl::string_view& rest,
    MaxEntFeatureAndClassIndex& out) {
  if (num_classes <= 2) {
    out.class_index = 0;
  } else {
    DecodeVarint32(&rest, &out.class_index);
  }

  type_indices_buf.clear();
  DecodeUint32ArrayWithSentinelBit(&rest, std::back_inserter(type_indices_buf));

  // Bias feature
  if (type_indices_buf[0] == 0) {
    return absl::OkStatus();
  }

  auto& feature = out.feature;
  feature.part_types.reserve(type_indices_buf.size());
  feature.part_values.reserve(type_indices_buf.size());
  for (std::size_t i = 0; i < type_indices_buf.size(); ++i) {
    uint32_t value_begin, value_size;
    DecodeVarint32(&rest, &value_begin);
    DecodeVarint32(&rest, &value_size);
    feature.part_types.emplace_back(
        FbStrView(feature_types.Get(type_indices_buf[i] - 1)));
    feature.part_values.emplace_back();
    if (feature_value_decoder != nullptr) {
      ABSL_RETURN_IF_ERROR(feature_value_decoder->Decode(
          feature_value_data.substr(value_begin, value_size),
          &feature.part_values.back()));
    } else {
      feature.part_values.back() =
          std::string(feature_value_data.substr(value_begin, value_size));
    }
  }
  return absl::OkStatus();
}

using FullDecodeResult = std::vector<
    std::vector<absl::InlinedVector<MaxEntFeatureAndClassIndex, 1>>>;

bool HasFeatureValueHuffmanCode(const MaxEntClassifierDebugData& data) {
  return data.feature_value_huffman_code() != nullptr &&
         flatbuffers::IsFieldPresent(
             &data, MaxEntClassifierDebugData::VT_FEATURE_VALUE_HUFFMAN_CODE) &&
         !data.feature_value_huffman_code()->empty();
}

absl::Status EncodeMaxEntFeatureAndClassIndex(
    std::size_t num_classes,
    const absl::flat_hash_map<absl::string_view, std::size_t>&
        feature_type_index,
    const StringsData& feature_value_data,
    const MaxEntFeatureAndClassIndex& feature_and_class, std::string* out) {
  if (num_classes > 2) EncodeVarint32(out, feature_and_class.class_index);
  const auto& feature = feature_and_class.feature;
  const std::size_t num_parts = feature.part_types.size();

  // Bias feature
  if (num_parts == 0) {
    std::array<uint32_t, 1> zero = {0};
    return EncodeUint32ArrayWithSentinelBit(out, absl::MakeSpan(zero));
  }

  const absl::Span<const std::string> part_types = feature.part_types;
  ABSL_RETURN_IF_ERROR(EncodeUint32ArrayWithSentinelBit(
      out, num_parts, [&feature_type_index, part_types](std::size_t i) {
        return feature_type_index.at(part_types[i]) + 1;
      }));

  for (std::size_t i = 0; i < num_parts; ++i) {
    const auto [index, length] =
        feature_value_data.Get(feature.part_values[i]).value();
    EncodeVarint32(out, index);
    EncodeVarint32(out, length);
  }
  return absl::OkStatus();
}

flatbuffers::Offset<flatbuffers::Vector<std::uint8_t>> EncodeOffsets(
    flatbuffers::FlatBufferBuilder& fb, absl::Span<const std::size_t> offsets) {
  // We don't need any indices as we only do forward decoding.
  elias_fano::Encoder2 ef_encoder(elias_fano::Options::Index::NONE);
  for (const auto offset : offsets) {
    CHECK(ef_encoder.Append(offset));  // Crash OK
  }
  absl::string_view encoded = ef_encoder.Finalize();
  return fb.CreateVector(reinterpret_cast<const std::uint8_t*>(encoded.data()),
                         encoded.size());
}

}  // namespace

absl::StatusOr<FullDecodeResult> DecodeMaxEntClassifierDebugData(
    const MaxEntClassifierModelAndDebugData* data) {
  const auto& models = *data->data_nested_root()->models();
  const auto& debug_data = *data->debug_data_nested_root();
  const absl::string_view features_data = absl::string_view(
      reinterpret_cast<const char*>(debug_data.features_data()->Data()),
      debug_data.features_data()->size());
  const auto& feature_types = *debug_data.feature_types();
  const auto feature_value_data = FbStrView(debug_data.feature_value_data());

  std::unique_ptr<HuffmanDecoder> feature_value_decoder = nullptr;
  if (HasFeatureValueHuffmanCode(debug_data)) {
    const auto huffman_code =
        absl::string_view(reinterpret_cast<const char*>(
                              debug_data.feature_value_huffman_code()->data()),
                          debug_data.feature_value_huffman_code()->size());
    feature_value_decoder = std::make_unique<HuffmanDecoder>(huffman_code);
    ABSL_RETURN_IF_ERROR(feature_value_decoder->status());
  }

  ABSL_ASSIGN_OR_RETURN(
      auto model_offsets_decoder,
      elias_fano::ForwardDecoder::Make(AsCharSpan(debug_data.model_offsets())));
  ABSL_ASSIGN_OR_RETURN(auto feature_offsets_decoder,
                        elias_fano::ForwardDecoder::Make(
                            AsCharSpan(debug_data.feature_offsets())));

  FullDecodeResult result;
  if (models.empty()) return result;

  // A transient buffer for decoding variable-length type indices array.
  std::vector<uint32_t> type_indices_buf;
  type_indices_buf.reserve(4);

  std::size_t model_index = 0;
  result.reserve(models.size());
  model_offsets_decoder.Next();
  while (!model_offsets_decoder.done()) {
    const std::size_t model_end = model_offsets_decoder.value();

    result.emplace_back();
    auto& out_model = result.back();
    const std::size_t num_classes = models.Get(model_index)->classes()->size();

    std::size_t feature_begin = feature_offsets_decoder.value();
    while (feature_begin < model_end) {
      feature_offsets_decoder.Next();
      const std::size_t feature_end = feature_offsets_decoder.value();
      out_model.emplace_back();
      auto& out_features = out_model.back();
      absl::string_view rest =
          features_data.substr(feature_begin, feature_end - feature_begin);
      while (!rest.empty()) {
        out_features.emplace_back();
        ABSL_RETURN_IF_ERROR(DecodeMaxEntFeatureAndClassIndex(
            num_classes, feature_types, feature_value_data,
            feature_value_decoder.get(), type_indices_buf, rest,
            out_features.back()));
      }
      feature_begin = feature_end;
    }

    ++model_index;
    model_offsets_decoder.Next();
  }

  return result;
}

std::pair<std::vector<std::string>, std::vector<std::string>>
MaxEntClassifierDebugDataEncoder::GetUniqueFeatureValuesAndTypes() {
  absl::flat_hash_set<std::string> fv_set, ft_set;
  for (const auto& model_feature : model_debug_features_) {
    for (const auto& hash_features : model_feature) {
      for (const auto& [feature, _] : hash_features) {
        for (const auto& type : feature.part_types) ft_set.insert(type);
        for (const auto& value : feature.part_values) fv_set.insert(value);
      }
    }
  }
  return std::make_pair(std::vector<std::string>(fv_set.begin(), fv_set.end()),
                        std::vector<std::string>(ft_set.begin(), ft_set.end()));
}

absl::StatusOr<flatbuffers::Offset<MaxEntClassifierModelAndDebugData>>
MaxEntClassifierDebugDataEncoder::Build(
    flatbuffers::FlatBufferBuilder& model_with_debug_fbb) && {
  auto [feature_values, feature_types] = GetUniqueFeatureValuesAndTypes();

  ABSL_ASSIGN_OR_RETURN(auto fv_data,
                        StringsData::Build(std::move(feature_values),
                                           /*encode_bpe_huffman=*/true));

  absl::c_sort(feature_types);
  absl::flat_hash_map<absl::string_view, std::size_t> type_index;
  for (auto& type : feature_types) type_index.emplace(type, type_index.size());

  std::vector<std::size_t> model_offsets;
  std::vector<std::size_t> feature_offsets;
  std::string features_data;
  for (std::size_t i = 0; i < model_debug_features_.size(); ++i) {
    model_offsets.push_back(features_data.size());
    const std::size_t num_classes = models_->Get(i)->classes()->size();
    for (const auto& hash_features : model_debug_features_[i]) {
      feature_offsets.push_back(features_data.size());
      for (const auto& feature_and_class : hash_features) {
        ABSL_RETURN_IF_ERROR(EncodeMaxEntFeatureAndClassIndex(
            num_classes, type_index, fv_data, feature_and_class,
            &features_data));
      }
    }
  }
  model_offsets.push_back(features_data.size());
  feature_offsets.push_back(features_data.size());

  flatbuffers::FlatBufferBuilder fbb;
  flatbuffers::Offset<flatbuffers::Vector<std::uint8_t>> fb_huffman_code = {0};
  if (!fv_data.huffman_code().empty()) {
    fbb.ForceVectorAlignment(fv_data.huffman_code().size(),
                             sizeof(std::uint8_t), 4);
    fb_huffman_code = fbb.CreateVector(
        reinterpret_cast<const std::uint8_t*>(fv_data.huffman_code().data()),
        fv_data.huffman_code().size());
  }

  const auto fb_features = fbb.CreateVector(
      reinterpret_cast<const std::uint8_t*>(features_data.data()),
      features_data.size());
  const auto fb_model_offsets = EncodeOffsets(fbb, model_offsets);
  const auto fb_feature_offsets = EncodeOffsets(fbb, feature_offsets);
  const auto fb_feature_types = fbb.CreateVectorOfStrings(feature_types);
  const auto fb_feature_cache = fbb.CreateString(fv_data.feature_cache_data());
  const auto fb_debug_data = CreateMaxEntClassifierDebugData(
      fbb, fb_features, fb_model_offsets, fb_feature_offsets, fb_feature_types,
      fb_feature_cache, fb_huffman_code);
  fbb.Finish(fb_debug_data);

  const auto fb_classifier = CreateVectorFromFlatBufferBuilder(
      *classifier_fbb_, &model_with_debug_fbb);
  const auto fb_debug =
      CreateVectorFromFlatBufferBuilder(fbb, &model_with_debug_fbb);
  return CreateMaxEntClassifierModelAndDebugData(model_with_debug_fbb,
                                                 fb_classifier, fb_debug);
}

}  // namespace subako_nlp
