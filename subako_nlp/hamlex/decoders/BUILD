# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Core Hamlex decoders.

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("//subako_nlp/bazel:flatbuffers.bzl", "cc_lite_flatbuffers_library", "flatbuffers_library")

package(
    default_applicable_licenses = ["//subako_nlp:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "entry_reference_decoder",
    hdrs = ["entry_reference_decoder.h"],
    deps = [
        "//subako_nlp/hamlex:entry_reference",
        "//subako_nlp/hamlex/decoders:varint32_decoder",
        "@abseil-cpp//absl/strings",
    ],
)

cc_library(
    name = "single_byte_decoder",
    hdrs = ["single_byte_decoder.h"],
    deps = ["@abseil-cpp//absl/strings"],
)

cc_library(
    name = "fixed_size_inline_string_decoder",
    hdrs = ["fixed_size_inline_string_decoder.h"],
    deps = ["@abseil-cpp//absl/strings"],
)

cc_library(
    name = "small_string_vector_element_decoder",
    hdrs = ["small_string_vector_element_decoder.h"],
    deps = [
        ":small_string_vector_cc_fbs",
        ":varint32_decoder",
        "@abseil-cpp//absl/strings",
        "@flatbuffers//:runtime_cc",
    ],
)

cc_library(
    name = "trie_string_list_decoder",
    hdrs = ["trie_string_list_decoder.h"],
    deps = [
        "//subako_nlp/hamlex:trie",
        "//subako_nlp/int_encoding:int_decode",
        "@abseil-cpp//absl/strings",
    ],
)

cc_library(
    name = "varint32_decoder",
    hdrs = ["varint32_decoder.h"],
    deps = [
        "//subako_nlp/int_encoding:int_decode",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/strings",
    ],
)

cc_library(
    name = "varint32_with_flags_decoder",
    hdrs = ["varint32_with_flags_decoder.h"],
    deps = [
        ":varint32_decoder",
        "//subako_nlp/hamlex:uint32_with_flags",
        "@abseil-cpp//absl/strings",
    ],
)

cc_library(
    name = "shrunk_array_element_decoder",
    hdrs = ["shrunk_array_element_decoder.h"],
    deps = [
        ":shrunk_array_cc_fbs",
        ":varint32_decoder",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings:string_view",
        "@abseil-cpp//absl/types:span",
        "@gloop//gloop/util/coding:shrunk-array",
    ],
)

flatbuffers_library(
    name = "shrunk_array_fbs",
    srcs = ["shrunk_array.fbs"],
)

cc_lite_flatbuffers_library(
    name = "shrunk_array_cc_fbs",
    deps = [":shrunk_array_fbs"],
)

flatbuffers_library(
    name = "small_string_vector_fbs",
    srcs = ["small_string_vector.fbs"],
)

cc_lite_flatbuffers_library(
    name = "small_string_vector_cc_fbs",
    deps = [":small_string_vector_fbs"],
)

flatbuffers_library(
    name = "shared_substring_with_huffman_data_fbs",
    srcs = ["shared_substring_with_huffman_data.fbs"],
)

cc_lite_flatbuffers_library(
    name = "shared_substring_with_huffman_data_cc_fbs",
    deps = [":shared_substring_with_huffman_data_fbs"],
)
