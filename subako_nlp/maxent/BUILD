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

# A framework for efficient MaxEnt (log-linear classifier) models training and inference.
#
# Suitable for use on memory- and performance- constrained devices.
# Supports multiple models with resource sharing.
#
# This is common in language processing tasks, where you often need one model per word.

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("//subako_nlp/bazel:flatbuffers.bzl", "cc_lite_flatbuffers_library", "flatbuffers_library")

package(
    default_applicable_licenses = ["//subako_nlp:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "maxent_classifier",
    srcs = ["maxent_classifier.cc"],
    hdrs = ["maxent_classifier.h"],
    deps = [
        ":maxent_classifier_data_cc_fbs",
        ":maxent_classifier_data_cc_fbs_transitive_deps",
        ":maxent_feature",
        "//subako_nlp/debug:table",
        "//subako_nlp/structured_perceptron:feature",
        "//subako_nlp/structured_perceptron:feature_indexer",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/functional:function_ref",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_macros",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:optional",
        "@abseil-cpp//absl/types:span",
        "@flatbuffers",
        "@gloop//gloop/util/gtl:comparator",
        "@gloop//gloop/util/status:ret_check",
        "@gloop//gloop/util/status:return",
        "@marisa-trie//:marisa-trie",
    ],
)

cc_library(
    name = "maxent_example",
    srcs = ["maxent_example.cc"],
    hdrs = ["maxent_example.h"],
    deps = [
        ":maxent_feature",
        "@abseil-cpp//absl/strings",
    ],
)

# A single MaxEnt feature or feature-cross and its string (de-)serialization.
cc_library(
    name = "maxent_feature",
    srcs = ["maxent_feature.cc"],
    hdrs = ["maxent_feature.h"],
    deps = [
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/container:inlined_vector",
        "@abseil-cpp//absl/functional:overload",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
        "@gloop//gloop/util/hash",
    ],
)

# Model data for inference.
flatbuffers_library(
    name = "maxent_classifier_data_fbs",
    srcs = ["maxent_classifier_data.fbs"],
    deps = ["//subako_nlp/structured_perceptron:feature_indexer_fbs"],
)

cc_lite_flatbuffers_library(
    name = "maxent_classifier_data_cc_fbs",
    deps = [":maxent_classifier_data_fbs"],
)

cc_library(
    name = "maxent_classifier_data_cc_fbs_transitive_deps",
    tags = ["keep_dep"],
    deps = [
        ":maxent_classifier_data_cc_fbs",
        "//subako_nlp/structured_perceptron:feature_indexer_cc_fbs",
    ],
)

flatbuffers_library(
    name = "maxent_classifier_debug_data_fbs",
    srcs = ["maxent_classifier_debug_data.fbs"],
    deps = [":maxent_classifier_data_fbs"],
)

cc_lite_flatbuffers_library(
    name = "maxent_classifier_debug_data_cc_fbs",
    deps = [":maxent_classifier_debug_data_fbs"],
)

cc_library(
    name = "maxent_classifier_debug_data_cc_fbs_transitive_deps",
    tags = ["keep_dep"],
    deps = [
        ":maxent_classifier_data_cc_fbs_transitive_deps",
        ":maxent_classifier_debug_data_cc_fbs",
    ],
)

cc_test(
    name = "maxent_feature_test",
    srcs = ["maxent_feature_test.cc"],
    deps = [
        ":maxent_feature",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
    ],
)

cc_library(
    name = "maxent_classifier_debug_data",
    srcs = ["maxent_classifier_debug_data.cc"],
    hdrs = ["maxent_classifier_debug_data.h"],
    deps = [
        ":maxent_classifier_data_cc_fbs",
        ":maxent_classifier_debug_data_cc_fbs",
        ":maxent_classifier_debug_data_cc_fbs_transitive_deps",
        ":maxent_feature",
        "//subako_nlp/flatbuffers:flatbuffers_build",
        "//subako_nlp/huffman_bpe:bpe",
        "//subako_nlp/huffman_bpe:huffman_code",
        "//subako_nlp/huffman_bpe:shared_substrings_builder",
        "//subako_nlp/int_encoding:int_decode",
        "//subako_nlp/int_encoding:int_encode",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/container:inlined_vector",
        "@abseil-cpp//absl/functional:function_ref",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_macros",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
        "@flatbuffers",
        "@gloop//gloop/util/coding/elias_fano:coding",
        "@gloop//gloop/util/coding/elias_fano:options",
        "@gloop//gloop/util/status:ret_check",
    ],
)

cc_test(
    name = "maxent_classifier_test",
    srcs = ["maxent_classifier_test.cc"],
    data = ["//subako_nlp/maxent/testdata:maxent_classifier_data.bin"],
    deps = [
        ":maxent_classifier",
        ":maxent_classifier_data_cc_fbs",
        ":maxent_classifier_data_cc_fbs_transitive_deps",
        ":maxent_feature",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/log:check",
    ],
)
