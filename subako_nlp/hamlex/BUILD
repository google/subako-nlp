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

# Core Hamlex implementation.

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("//subako_nlp/bazel:flatbuffers.bzl", "cc_lite_flatbuffers_library", "flatbuffers_library")

package(
    default_applicable_licenses = ["//subako_nlp:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "field_decoder",
    hdrs = ["field_decoder.h"],
    deps = [
        ":field_id",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_builder",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/utility",
    ],
)

cc_library(
    name = "entry_decoder",
    hdrs = ["entry_decoder.h"],
    deps = [
        ":field_decoder",
        ":field_id",
        ":fields_mask",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
    ],
)

cc_library(
    name = "field_id",
    hdrs = ["field_id.h"],
)

cc_library(
    name = "fields_mask",
    hdrs = ["fields_mask.h"],
    deps = [
        ":field_id",
        "//subako_nlp/int_encoding:int_decode",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/numeric:bits",
    ],
)

cc_library(
    name = "entry_list_decoder",
    hdrs = ["entry_list_decoder.h"],
    deps = [
        ":entry_decoder",
        ":trie",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/strings",
    ],
)

# Note: OSS Bazel consumers passing global `--copt=-fno-exceptions` must exempt
# `marisa_trie_map.cc` via `--per_file_copt` (e.g.
# `--per_file_copt=.*marisa_trie_map\.cc$@-fexceptions`) so exception handling
# remains enabled for catching `marisa::Trie::map` errors.
cc_library(
    name = "marisa_trie_map",
    srcs = ["marisa_trie_map.cc"],
    hdrs = ["marisa_trie_map.h"],
    copts = select({
        "@rules_cc//cc/compiler:msvc-cl": ["/EHsc"],
        "@rules_cc//cc/compiler:clang-cl": ["/EHsc"],
        "//conditions:default": ["-fexceptions"],
    }),
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    deps = [
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
        "@marisa-trie//:marisa-trie",
    ],
)

cc_library(
    name = "trie",
    hdrs = ["trie.h"],
    deps = [
        ":marisa_trie_map",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
        "@flatbuffers//:runtime_cc",
        "@marisa-trie//:marisa-trie",
    ],
)

cc_library(
    name = "trie_map",
    hdrs = ["trie_map.h"],
    deps = [
        ":trie",
        "@abseil-cpp//absl/strings",
    ],
)

cc_library(
    name = "list_offsets",
    srcs = ["list_offsets.cc"],
    hdrs = ["list_offsets.h"],
    deps = [
        "//subako_nlp/int_encoding:elias_fano_validation",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_macros",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
        "@flatbuffers//:runtime_cc",
        "@gloop//gloop/util/coding/elias_fano:coding",
        "@gloop//gloop/util/coding/elias_fano:options",
    ],
)

cc_library(
    name = "entry_list_trie",
    hdrs = ["entry_list_trie.h"],
    deps = [
        ":entry_list_decoder",
        ":entry_list_trie_cc_fbs",
        ":list_offsets",
        ":trie",
        ":trie_map",
        "//subako_nlp/int_encoding:int_decode",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_macros",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings:string_view",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_library(
    name = "sparse_int_to_int_map",
    srcs = ["sparse_int_to_int_map.cc"],
    hdrs = ["sparse_int_to_int_map.h"],
    deps = [
        ":sparse_int_to_int_map_cc_fbs",
        ":sparse_int_to_int_map_cc_fbs_transitive_deps",
        "//subako_nlp/hamlex/decoders:shrunk_array_element_decoder",
        "//subako_nlp/int_encoding:elias_fano_validation",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_macros",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/types:span",
        "@gloop//gloop/util/coding/elias_fano:coding",
        "@gloop//gloop/util/coding/elias_fano:options",
    ],
)

flatbuffers_library(
    name = "sparse_int_to_int_map_fbs",
    srcs = ["sparse_int_to_int_map.fbs"],
    deps = ["//subako_nlp/hamlex/decoders:shrunk_array_fbs"],
)

cc_lite_flatbuffers_library(
    name = "sparse_int_to_int_map_cc_fbs",
    deps = [":sparse_int_to_int_map_fbs"],
)

cc_library(
    name = "sparse_int_to_int_map_cc_fbs_transitive_deps",
    tags = ["keep_dep"],
    deps = [
        ":sparse_int_to_int_map_cc_fbs",
        "//subako_nlp/hamlex/decoders:shrunk_array_cc_fbs",
    ],
)

cc_library(
    name = "entry_reference",
    hdrs = ["entry_reference.h"],
)

cc_library(
    name = "uint32_with_flags",
    hdrs = ["uint32_with_flags.h"],
)

flatbuffers_library(
    name = "entry_list_trie_fbs",
    srcs = ["entry_list_trie.fbs"],
)

cc_lite_flatbuffers_library(
    name = "entry_list_trie_cc_fbs",
    deps = [":entry_list_trie_fbs"],
)

cc_test(
    name = "field_decoder_test",
    srcs = ["field_decoder_test.cc"],
    deps = [
        ":field_decoder",
        "//subako_nlp/hamlex/decoders:fixed_size_inline_string_decoder",
        "//subako_nlp/hamlex/decoders:single_byte_decoder",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/strings:string_view",
    ],
)

cc_test(
    name = "fields_mask_test",
    srcs = ["fields_mask_test.cc"],
    deps = [
        ":field_id",
        ":fields_mask",
        "//subako_nlp/testing:subako_nlp_test_main",
    ],
)

cc_test(
    name = "entry_decoder_test",
    srcs = ["entry_decoder_test.cc"],
    deps = [
        ":entry_decoder",
        ":field_decoder",
        "//subako_nlp/hamlex/decoders:fixed_size_inline_string_decoder",
        "//subako_nlp/hamlex/decoders:single_byte_decoder",
        "//subako_nlp/int_encoding:int_encode",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/strings:string_view",
    ],
)

cc_test(
    name = "entry_list_decoder_test",
    srcs = ["entry_list_decoder_test.cc"],
    deps = [
        ":entry_decoder",
        ":entry_list_decoder",
        ":field_decoder",
        "//subako_nlp/hamlex/decoders:fixed_size_inline_string_decoder",
        "//subako_nlp/hamlex/decoders:single_byte_decoder",
        "//subako_nlp/int_encoding:int_encode",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
    ],
)

cc_test(
    name = "trie_test",
    srcs = ["trie_test.cc"],
    deps = [
        ":entry_list_trie_cc_fbs",
        ":marisa_trie_map",
        ":trie",
        "//subako_nlp/hamlex/testing:trie_data",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/strings:string_view",
        "@abseil-cpp//absl/types:span",
        "@flatbuffers//:runtime_cc",
        "@marisa-trie//:marisa-trie",
    ],
)

cc_test(
    name = "trie_map_test",
    srcs = ["trie_map_test.cc"],
    deps = [
        ":trie",
        ":trie_map",
        "//subako_nlp/hamlex/testing:trie_data",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/strings:string_view",
    ],
)

cc_test(
    name = "list_offsets_test",
    srcs = ["list_offsets_test.cc"],
    deps = [
        ":list_offsets",
        "//subako_nlp/hamlex/builder:list_offsets_builder",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/strings:string_view",
        "@abseil-cpp//absl/types:span",
        "@flatbuffers//:runtime_cc",
        "@gloop//gloop/util/coding/elias_fano:coding",
        "@gloop//gloop/util/coding/elias_fano:options",
    ],
)

cc_test(
    name = "entry_list_trie_test",
    srcs = ["entry_list_trie_test.cc"],
    deps = [
        ":entry_list_trie",
        ":entry_list_trie_cc_fbs",
        ":field_decoder",
        "//subako_nlp/hamlex/builder:list_offsets_builder",
        "//subako_nlp/hamlex/decoders:single_byte_decoder",
        "//subako_nlp/hamlex/testing:trie_data",
        "//subako_nlp/int_encoding:int_encode",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:string_view",
        "@abseil-cpp//absl/types:span",
        "@flatbuffers//:runtime_cc",
    ],
)
