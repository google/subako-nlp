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

load("@protobuf//bazel:cc_proto_library.bzl", "cc_proto_library")
load("@protobuf//bazel:proto_library.bzl", "proto_library")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("//subako_nlp/bazel:flatbuffers.bzl", "cc_lite_flatbuffers_library", "flatbuffers_library")

package(
    default_applicable_licenses = ["//subako_nlp:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "feature",
    srcs = ["feature.cc"],
    hdrs = ["feature.h"],
    deps = [
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_test(
    name = "feature_test",
    srcs = ["feature_test.cc"],
    deps = [
        ":feature",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/strings",
    ],
)

flatbuffers_library(
    name = "feature_indexer_fbs",
    srcs = ["feature_indexer.fbs"],
)

cc_lite_flatbuffers_library(
    name = "feature_indexer_cc_fbs",
    deps = [":feature_indexer_fbs"],
)

cc_library(
    name = "feature_indexer",
    srcs = ["feature_indexer.cc"],
    hdrs = ["feature_indexer.h"],
    deps = [
        ":feature",
        ":feature_indexer_cc_fbs",
        "//subako_nlp/int_encoding:elias_fano_validation",
        "@abseil-cpp//absl/base:core_headers",
        "@abseil-cpp//absl/functional:function_ref",
        "@abseil-cpp//absl/numeric:bits",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_macros",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
        "@flatbuffers",
        "@gloop//gloop/strings:numbers",
        "@gloop//gloop/util/coding/elias_fano:coding",
        "@gloop//gloop/util/coding/elias_fano:options",
        "@gloop//gloop/util/hash:farmhash",
        "@gloop//gloop/util/status:ret_check",
        "@xxhash",
    ],
)

cc_test(
    name = "feature_indexer_test",
    srcs = ["feature_indexer_test.cc"],
    deps = [
        ":feature",
        ":feature_indexer",
        ":feature_indexer_build",
        ":feature_indexer_cc_fbs",
        ":mutable_feature_indexer",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/container:btree",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/log:check",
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
    name = "feature_indexer_build",
    srcs = ["feature_indexer_build.cc"],
    hdrs = ["feature_indexer_build.h"],
    deps = [
        ":feature",
        ":feature_indexer",
        ":feature_indexer_cc_fbs",
        "//subako_nlp/flatbuffers:flatbuffers_build",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/container:inlined_vector",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/numeric:bits",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_macros",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:string_view",
        "@abseil-cpp//absl/types:span",
        "@flatbuffers",
        "@gloop//gloop/strings:numbers",
        "@gloop//gloop/util/coding/elias_fano:coding",
        "@gloop//gloop/util/coding/elias_fano:options",
        "@gloop//gloop/util/status:ret_check",
    ],
)

cc_test(
    name = "feature_indexer_build_test",
    srcs = ["feature_indexer_build_test.cc"],
    deps = [
        ":feature",
        ":feature_indexer",
        ":feature_indexer_build",
        ":feature_indexer_cc_fbs",
        ":mutable_feature_weights",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/container:inlined_vector",
        "@abseil-cpp//absl/status",
        "@flatbuffers",
        "@gloop//gloop/util/gtl:iterator_range",
    ],
)

cc_library(
    name = "feature_indexer_quantize",
    srcs = ["feature_indexer_quantize.cc"],
    hdrs = ["feature_indexer_quantize.h"],
    deps = [
        ":feature",
        ":feature_indexer",
        ":feature_indexer_build",
        ":feature_indexer_cc_fbs",
        "//subako_nlp/structured_perceptron/trainer:quantize_weights",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_macros",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/types:span",
        "@flatbuffers//:runtime_cc",
        "@gloop//gloop/util/status:ret_check",
    ],
)

cc_test(
    name = "feature_indexer_quantize_test",
    srcs = ["feature_indexer_quantize_test.cc"],
    deps = [
        ":feature",
        ":feature_indexer",
        ":feature_indexer_build",
        ":feature_indexer_cc_fbs",
        ":feature_indexer_quantize",
        ":mutable_feature_indexer",
        "//subako_nlp/structured_perceptron/trainer:quantize_weights",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/strings",
        "@flatbuffers",
    ],
)

cc_library(
    name = "mutable_feature_indexer",
    srcs = ["mutable_feature_indexer.cc"],
    hdrs = ["mutable_feature_indexer.h"],
    deps = [
        ":feature",
        ":feature_indexer",
        ":feature_indexer_build",
        ":feature_indexer_cc_fbs",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/container:inlined_vector",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_builder",
        "@abseil-cpp//absl/status:status_macros",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/types:span",
        "@flatbuffers//:runtime_cc",
    ],
)

cc_library(
    name = "mutable_feature_weights",
    hdrs = ["mutable_feature_weights.h"],
    deps = [
        ":feature",
        ":feature_indexer",
        ":feature_indexer_build",
        ":feature_indexer_cc_fbs",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/container:inlined_vector",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_builder",
        "@abseil-cpp//absl/status:status_macros",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/types:span",
        "@flatbuffers//:runtime_cc",
    ],
)

cc_library(
    name = "concurrent_feature_collector",
    srcs = ["concurrent_feature_collector.cc"],
    hdrs = ["concurrent_feature_collector.h"],
    deps = [
        ":feature",
        ":feature_indexer",
        ":feature_indexer_build",
        ":feature_indexer_cc_fbs",
        ":mutable_feature_weights",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/base:core_headers",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_builder",
        "@abseil-cpp//absl/status:status_macros",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/synchronization",
        "@abseil-cpp//absl/types:span",
        "@gloop//gloop/strings:numbers",
    ],
)

cc_test(
    name = "concurrent_feature_collector_test",
    srcs = ["concurrent_feature_collector_test.cc"],
    deps = [
        ":concurrent_feature_collector",
        ":feature",
        ":feature_indexer",
        ":feature_indexer_build",
        ":feature_indexer_cc_fbs",
        ":mutable_feature_weights",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@flatbuffers",
        "@gloop//gloop/thread/fiber/contrib/bounded_bundle",
    ],
)

proto_library(
    name = "evaluation_proto",
    srcs = ["evaluation.proto"],
)

cc_proto_library(
    name = "evaluation_cc_proto",
    deps = [":evaluation_proto"],
)

cc_library(
    name = "metric",
    srcs = ["metric.cc"],
    hdrs = ["metric.h"],
    deps = [
        ":evaluation_cc_proto",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
        "@protobuf//:protobuf_lite",
    ],
)

cc_test(
    name = "metric_test",
    srcs = ["metric_test.cc"],
    deps = [
        ":evaluation_cc_proto",
        ":metric",
        "//subako_nlp/testing:subako_nlp_test_main",
    ],
)

cc_library(
    name = "metric_aggregator",
    srcs = ["metric_aggregator.cc"],
    hdrs = ["metric_aggregator.h"],
    deps = [
        ":evaluation_cc_proto",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:string_view",
        "@gloop//gloop/util/status:ret_check",
    ],
)

cc_test(
    name = "metric_aggregator_test",
    srcs = ["metric_aggregator_test.cc"],
    deps = [
        ":evaluation_cc_proto",
        ":metric_aggregator",
        "//subako_nlp/testing:subako_nlp_test_main",
    ],
)
