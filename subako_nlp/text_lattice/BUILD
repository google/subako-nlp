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
    name = "ambiguity_calculator",
    hdrs = ["ambiguity_calculator.h"],
    deps = [
        ":cut_points",
        ":text_lattice",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/base:core_headers",
        "@abseil-cpp//absl/base:nullability",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@gloop//gloop/util/gtl:iterator_range",
    ],
)

cc_test(
    name = "ambiguity_calculator_test",
    srcs = ["ambiguity_calculator_test.cc"],
    deps = [
        ":ambiguity_calculator",
        ":text_lattice",
        ":text_lattice_node",
        "//subako_nlp/testing:subako_nlp_test_main",
    ],
)

cc_library(
    name = "decoder",
    hdrs = ["decoder.h"],
    deps = [":text_lattice"],
)

cc_library(
    name = "nodes_iterator",
    hdrs = ["nodes_iterator.h"],
    deps = [
        ":nodes_array_iterator",
        "@abseil-cpp//absl/base:core_headers",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/types:span",
        "@gloop//gloop/util/gtl:iterator_range",
    ],
)

cc_test(
    name = "nodes_iterator_test",
    size = "small",
    srcs = ["nodes_iterator_test.cc"],
    deps = [
        ":nodes_array_iterator",
        ":nodes_iterator",
        ":text_lattice_node",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/strings:string_view",
        "@gloop//gloop/util/gtl:iterator_range",
    ],
)

cc_library(
    name = "paths_iterator",
    hdrs = ["paths_iterator.h"],
    deps = [
        "@abseil-cpp//absl/container:btree",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/memory",
        "@abseil-cpp//absl/types:span",
        "@gloop//gloop/util/gtl:unique_array",
    ],
)

cc_test(
    name = "paths_iterator_test",
    srcs = ["paths_iterator_test.cc"],
    deps = [
        ":paths_iterator",
        ":text_lattice",
        ":text_lattice_node",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/strings:string_view",
    ],
)

cc_library(
    name = "text_lattice",
    hdrs = ["text_lattice.h"],
    deps = [
        ":nodes_array_iterator",
        ":nodes_iterator",
        ":text_lattice_node",
        "//subako_nlp/mallocator",
        "//subako_nlp/unicode:unicode_string",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_macros",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
        "@gloop//gloop/util/gtl:iterator_range",
    ],
)

cc_test(
    name = "text_lattice_test",
    srcs = ["text_lattice_test.cc"],
    deps = [
        ":text_lattice",
        ":text_lattice_node",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_library(
    name = "text_lattice_node",
    hdrs = ["text_lattice_node.h"],
    deps = [
        "//subako_nlp/unicode:unicode_string",
        "@abseil-cpp//absl/base:core_headers",
        "@abseil-cpp//absl/container:inlined_vector",
        "@abseil-cpp//absl/strings",
    ],
)

cc_library(
    name = "cut_points",
    hdrs = ["cut_points.h"],
    deps = [
        ":nodes_array_iterator",
        ":text_lattice",
        "@abseil-cpp//absl/base:core_headers",
        "@abseil-cpp//absl/base:nullability",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@gloop//gloop/util/gtl:iterator_range",
    ],
)

cc_test(
    name = "cut_points_test",
    srcs = ["cut_points_test.cc"],
    deps = [
        ":cut_points",
        ":text_lattice",
        ":text_lattice_node",
        "//subako_nlp/testing:subako_nlp_test_main",
    ],
)

cc_library(
    name = "viterbi_decoder_node_data",
    hdrs = ["viterbi_decoder_node_data.h"],
    deps = [":text_lattice_node"],
)

cc_library(
    name = "viterbi_decoder",
    hdrs = ["viterbi_decoder.h"],
    deps = [
        ":decoder",
        ":text_lattice",
        ":viterbi_decoder_node_data",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/functional:function_ref",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_library(
    name = "nodes_array_iterator",
    hdrs = ["nodes_array_iterator.h"],
    deps = [
        ":text_lattice_node",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_test(
    name = "viterbi_decoder_test",
    srcs = ["viterbi_decoder_test.cc"],
    deps = [
        ":text_lattice",
        ":text_lattice_node",
        ":viterbi_decoder",
        ":viterbi_decoder_node_data",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_library(
    name = "lattice_viz",
    srcs = ["lattice_viz.cc"],
    hdrs = ["lattice_viz.h"],
    deps = [
        ":text_lattice",
        ":text_lattice_node",
        "//subako_nlp/json:json_escape",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_test(
    name = "lattice_viz_test",
    srcs = ["lattice_viz_test.cc"],
    deps = [
        ":lattice_viz",
        ":text_lattice",
        ":text_lattice_node",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/strings",
    ],
)
