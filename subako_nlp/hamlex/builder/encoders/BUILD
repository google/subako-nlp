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
    name = "entry_reference_encoder",
    hdrs = ["entry_reference_encoder.h"],
    deps = [
        ":varint32_encoder",
        "//subako_nlp/hamlex:entry_reference",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_macros",
    ],
)

cc_library(
    name = "fixed_size_inline_string_encoder",
    hdrs = ["fixed_size_inline_string_encoder.h"],
    deps = [
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/strings",
        "@gloop//gloop/util/status:ret_check",
    ],
)

cc_library(
    name = "single_byte_encoder",
    hdrs = ["single_byte_encoder.h"],
    deps = ["@abseil-cpp//absl/status"],
)

cc_library(
    name = "small_string_set_element_encoder",
    hdrs = ["small_string_set_element_encoder.h"],
    deps = [
        "//subako_nlp/hamlex/builder:small_string_vector_builder",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_macros",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings:string_view",
        "@gloop//gloop/util/status:ret_check",
    ],
)

cc_library(
    name = "trie_string_list_encoder",
    hdrs = ["trie_string_list_encoder.h"],
    deps = [
        "//subako_nlp/hamlex:trie",
        "//subako_nlp/int_encoding:int_encode",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_builder",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
        "@gloop//gloop/util/status:ret_check",
    ],
)

cc_library(
    name = "varint32_encoder",
    hdrs = ["varint32_encoder.h"],
    deps = ["//subako_nlp/int_encoding:int_encode"],
)

cc_test(
    name = "entry_reference_encoder_test",
    srcs = ["entry_reference_encoder_test.cc"],
    deps = [
        ":entry_reference_encoder",
        "//subako_nlp/hamlex/decoders:entry_reference_decoder",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/strings",
    ],
)

cc_library(
    name = "varint32_with_flags_encoder",
    hdrs = ["varint32_with_flags_encoder.h"],
    deps = [
        "//subako_nlp/hamlex:uint32_with_flags",
        "//subako_nlp/int_encoding:int_encode",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/strings:str_format",
    ],
)

cc_test(
    name = "varint32_with_flags_encoder_test",
    srcs = ["varint32_with_flags_encoder_test.cc"],
    deps = [
        ":varint32_with_flags_encoder",
        "//subako_nlp/hamlex/decoders:varint32_decoder",
        "//subako_nlp/hamlex/decoders:varint32_with_flags_decoder",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/strings",
    ],
)

cc_test(
    name = "fixed_size_inline_string_encoder_test",
    srcs = ["fixed_size_inline_string_encoder_test.cc"],
    deps = [
        ":fixed_size_inline_string_encoder",
        "//subako_nlp/hamlex/decoders:fixed_size_inline_string_decoder",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/strings",
    ],
)

cc_test(
    name = "single_byte_encoder_test",
    srcs = ["single_byte_encoder_test.cc"],
    deps = [
        ":single_byte_encoder",
        "//subako_nlp/hamlex/decoders:single_byte_decoder",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/strings",
    ],
)

cc_test(
    name = "small_string_set_element_encoder_test",
    srcs = ["small_string_set_element_encoder_test.cc"],
    deps = [
        ":small_string_set_element_encoder",
        "//subako_nlp/hamlex/builder:small_string_vector_builder",
        "//subako_nlp/hamlex/decoders:small_string_vector_cc_fbs",
        "//subako_nlp/hamlex/decoders:small_string_vector_element_decoder",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/strings",
        "@flatbuffers//:runtime_cc",
    ],
)

cc_test(
    name = "trie_string_list_encoder_test",
    srcs = ["trie_string_list_encoder_test.cc"],
    deps = [
        ":trie_string_list_encoder",
        "//subako_nlp/hamlex:trie",
        "//subako_nlp/hamlex/builder:trie_builder",
        "//subako_nlp/hamlex/decoders:trie_string_list_decoder",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/strings",
    ],
)
