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
    name = "bpe",
    srcs = ["bpe.cc"],
    hdrs = ["bpe.h"],
    deps = [
        ":huffman_code",
        "//subako_nlp/unicode:utf8_decode",
        "//subako_nlp/unicode:utf8_encode",
        "@abseil-cpp//absl/container:btree",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_macros",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
        "@gloop//gloop/util/hash:farmhash",
        "@gloop//gloop/util/status:ret_check",
    ],
)

cc_test(
    name = "bpe_test",
    srcs = ["bpe_test.cc"],
    deps = [
        ":bpe",
        ":huffman_code",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/random",
        "@abseil-cpp//absl/random:distributions",
        "@abseil-cpp//absl/strings",
    ],
)

cc_library(
    name = "huffman_code",
    srcs = ["huffman_code.cc"],
    hdrs = ["huffman_code.h"],
    deps = [
        "//subako_nlp/int_encoding:int_decode",
        "//subako_nlp/int_encoding:int_encode",
        "@abseil-cpp//absl/container:btree",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_macros",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
        "@gloop//gloop/util/coding",
        "@gloop//gloop/util/status:ret_check",
    ],
)

cc_test(
    name = "huffman_code_test",
    srcs = ["huffman_code_test.cc"],
    deps = [
        ":huffman_code",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/container:btree",
        "@abseil-cpp//absl/random",
        "@abseil-cpp//absl/random:distributions",
        "@abseil-cpp//absl/strings",
    ],
)

cc_library(
    name = "shared_substrings_builder",
    srcs = ["shared_substrings_builder.cc"],
    hdrs = ["shared_substrings_builder.h"],
    deps = [
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/container:inlined_vector",
        "@abseil-cpp//absl/strings",
    ],
)

cc_test(
    name = "shared_substrings_builder_test",
    srcs = ["shared_substrings_builder_test.cc"],
    deps = [
        ":shared_substrings_builder",
        "//subako_nlp/testing:subako_nlp_test_main",
    ],
)
