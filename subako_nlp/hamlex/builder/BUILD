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

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

package(
    default_applicable_licenses = ["//subako_nlp:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "field_encoder",
    hdrs = ["field_encoder.h"],
    deps = [
        ":fields_mask_encoder",
        "//subako_nlp/hamlex:field_id",
        "@abseil-cpp//absl/status",
    ],
)

cc_library(
    name = "fields_mask_encoder",
    hdrs = ["fields_mask_encoder.h"],
    deps = [
        "//subako_nlp/hamlex:field_id",
        "//subako_nlp/int_encoding:int_encode",
    ],
)

cc_library(
    name = "aligned_data",
    hdrs = ["aligned_data.h"],
    deps = [
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
        "@gloop//gloop/util/gtl:unique_array",
    ],
)

cc_library(
    name = "list_offsets_builder",
    srcs = ["list_offsets_builder.cc"],
    hdrs = ["list_offsets_builder.h"],
    deps = [
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
        "@flatbuffers//:runtime_cc",
        "@gloop//gloop/util/coding/elias_fano:coding",
        "@gloop//gloop/util/coding/elias_fano:options",
    ],
)

cc_library(
    name = "trie_builder",
    srcs = ["trie_builder.cc"],
    hdrs = ["trie_builder.h"],
    deps = [
        ":aligned_data",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
        "@flatbuffers//:runtime_cc",
        "@gloop//gloop/strings:ostringstream",
        "@marisa-trie//:marisa-trie",
    ],
)

cc_library(
    name = "entry_list_trie_builder",
    srcs = ["entry_list_trie_builder.cc"],
    hdrs = ["entry_list_trie_builder.h"],
    deps = [
        ":aligned_data",
        ":field_encoder",
        ":list_offsets_builder",
        ":trie_builder",
        "//subako_nlp/hamlex:entry_list_trie_cc_fbs",
        "//subako_nlp/int_encoding:int_encode",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
        "@flatbuffers//:runtime_cc",
        "@gloop//gloop/strings:ostringstream",
        "@marisa-trie//:marisa-trie",
    ],
)

cc_library(
    name = "small_string_vector_builder",
    hdrs = ["small_string_vector_builder.h"],
    deps = [
        "//subako_nlp/hamlex/decoders:small_string_vector_cc_fbs",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_builder",
        "@abseil-cpp//absl/status:status_macros",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
        "@flatbuffers//:runtime_cc",
        "@gloop//gloop/util/status:ret_check",
    ],
)

cc_library(
    name = "shrunk_array_builder",
    srcs = ["shrunk_array_builder.cc"],
    hdrs = ["shrunk_array_builder.h"],
    deps = [
        "//subako_nlp/hamlex/decoders:shrunk_array_cc_fbs",
        "@abseil-cpp//absl/types:span",
        "@flatbuffers//:runtime_cc",
        "@gloop//gloop/util/coding:shrunk-array",
        "@gloop//gloop/util/gtl:unique_array",
    ],
)

cc_library(
    name = "sparse_int_to_int_map_builder",
    srcs = ["sparse_int_to_int_map_builder.cc"],
    hdrs = ["sparse_int_to_int_map_builder.h"],
    deps = [
        ":shrunk_array_builder",
        "//subako_nlp/hamlex:sparse_int_to_int_map_cc_fbs",
        "//subako_nlp/hamlex:sparse_int_to_int_map_cc_fbs_transitive_deps",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/strings:string_view",
        "@abseil-cpp//absl/types:span",
        "@flatbuffers//:runtime_cc",
        "@gloop//gloop/util/coding/elias_fano:coding",
        "@gloop//gloop/util/coding/elias_fano:options",
        "@gloop//gloop/util/gtl:unique_array",
    ],
)

cc_test(
    name = "fields_mask_encoder_test",
    srcs = ["fields_mask_encoder_test.cc"],
    deps = [
        ":fields_mask_encoder",
        "//subako_nlp/hamlex:field_id",
        "//subako_nlp/hamlex:fields_mask",
        "//subako_nlp/int_encoding:int_decode",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/strings",
    ],
)

cc_test(
    name = "field_encoder_test",
    srcs = ["field_encoder_test.cc"],
    deps = [
        ":field_encoder",
        "//subako_nlp/hamlex/builder/encoders:fixed_size_inline_string_encoder",
        "//subako_nlp/hamlex/builder/encoders:single_byte_encoder",
        "//subako_nlp/int_encoding:int_decode",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/strings:string_view",
    ],
)

cc_test(
    name = "trie_builder_test",
    srcs = ["trie_builder_test.cc"],
    deps = [
        ":trie_builder",
        "//subako_nlp/hamlex:trie",
        "//subako_nlp/testing:subako_nlp_test_main",
    ],
)

cc_test(
    name = "entry_list_trie_builder_test",
    srcs = ["entry_list_trie_builder_test.cc"],
    deps = [
        ":entry_list_trie_builder",
        ":field_encoder",
        ":trie_builder",
        "//subako_nlp/hamlex:entry_list_trie",
        "//subako_nlp/hamlex:field_decoder",
        "//subako_nlp/hamlex/builder/encoders:fixed_size_inline_string_encoder",
        "//subako_nlp/hamlex/builder/encoders:single_byte_encoder",
        "//subako_nlp/hamlex/decoders:fixed_size_inline_string_decoder",
        "//subako_nlp/hamlex/decoders:single_byte_decoder",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/strings:string_view",
        "@flatbuffers//:runtime_cc",
    ],
)

cc_test(
    name = "small_string_vector_builder_test",
    srcs = ["small_string_vector_builder_test.cc"],
    deps = [
        ":small_string_vector_builder",
        "//subako_nlp/hamlex/decoders:small_string_vector_cc_fbs",
        "//subako_nlp/hamlex/decoders:small_string_vector_element_decoder",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/strings:string_view",
        "@flatbuffers//:runtime_cc",
    ],
)

cc_test(
    name = "shrunk_array_builder_test",
    srcs = ["shrunk_array_builder_test.cc"],
    deps = [
        ":shrunk_array_builder",
        "//subako_nlp/hamlex/builder/encoders:varint32_encoder",
        "//subako_nlp/hamlex/decoders:shrunk_array_cc_fbs",
        "//subako_nlp/hamlex/decoders:shrunk_array_element_decoder",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/strings:string_view",
        "@flatbuffers//:runtime_cc",
    ],
)

cc_test(
    name = "sparse_int_to_int_map_builder_test",
    srcs = ["sparse_int_to_int_map_builder_test.cc"],
    deps = [
        ":sparse_int_to_int_map_builder",
        "//subako_nlp/hamlex:sparse_int_to_int_map",
        "//subako_nlp/hamlex:sparse_int_to_int_map_cc_fbs",
        "//subako_nlp/hamlex/decoders:shrunk_array_cc_fbs",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/types:span",
        "@flatbuffers//:runtime_cc",
        "@gloop//gloop/util/coding/elias_fano:coding",
        "@gloop//gloop/util/coding/elias_fano:options",
    ],
)

cc_test(
    name = "list_offsets_builder_test",
    srcs = ["list_offsets_builder_test.cc"],
    deps = [
        ":list_offsets_builder",
        "//subako_nlp/hamlex:list_offsets",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/strings",
        "@flatbuffers//:runtime_cc",
    ],
)
