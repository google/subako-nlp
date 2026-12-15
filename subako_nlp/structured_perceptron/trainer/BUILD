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

package(
    default_applicable_licenses = ["//subako_nlp:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "arow_fobos_optimizer",
    srcs = ["arow_fobos_optimizer.cc"],
    hdrs = ["arow_fobos_optimizer.h"],
    deps = [
        ":instance",
        ":optimizer",
        "//subako_nlp/structured_perceptron:feature",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@gloop//gloop/util/status:ret_check",
    ],
)

cc_library(
    name = "instance",
    srcs = ["instance.cc"],
    hdrs = ["instance.h"],
    deps = [
        "//subako_nlp/structured_perceptron:evaluation_cc_proto",
        "//subako_nlp/structured_perceptron:feature",
        "@abseil-cpp//absl/container:flat_hash_map",
    ],
)

cc_test(
    name = "instance_test",
    srcs = ["instance_test.cc"],
    deps = [
        ":instance",
        "//subako_nlp/structured_perceptron:feature",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/container:flat_hash_map",
    ],
)

cc_library(
    name = "online_trainer",
    srcs = ["online_trainer.cc"],
    hdrs = ["online_trainer.h"],
    deps = [
        ":instance",
        ":optimizer",
        "//subako_nlp/structured_perceptron:feature",
        "//subako_nlp/structured_perceptron:metric_aggregator",
        "@abseil-cpp//absl/base:nullability",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/random:distributions",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_macros",
        "@abseil-cpp//absl/synchronization",
        "@gloop//gloop/base:sysinfo",
        "@gloop//gloop/thread/fiber/contrib/bounded_bundle",
        "@gloop//gloop/util/status:ret_check",
    ],
)

cc_test(
    name = "online_trainer_test",
    srcs = ["online_trainer_test.cc"],
    data = ["testdata/iris.data"],
    deps = [
        ":instance",
        ":online_trainer",
        ":optimizer",
        ":optimizer_from_params",
        ":optimizer_params_cc_proto",
        "//subako_nlp/structured_perceptron:feature",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_library(
    name = "optimizer",
    srcs = ["optimizer.cc"],
    hdrs = ["optimizer.h"],
    deps = [
        ":instance",
        "//subako_nlp/structured_perceptron:feature",
        "@abseil-cpp//absl/status",
    ],
)

proto_library(
    name = "optimizer_params",
    srcs = ["optimizer_params.proto"],
)

cc_proto_library(
    name = "optimizer_params_cc_proto",
    deps = [":optimizer_params"],
)

cc_library(
    name = "optimizer_from_params",
    srcs = ["optimizer_from_params.cc"],
    hdrs = ["optimizer_from_params.h"],
    deps = [
        ":arow_fobos_optimizer",
        ":optimizer",
        ":optimizer_params_cc_proto",
        "@abseil-cpp//absl/status:statusor",
    ],
)

cc_library(
    name = "quantize_weights",
    srcs = ["quantize_weights.cc"],
    hdrs = ["quantize_weights.h"],
    deps = [
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/strings:string_view",
        "@abseil-cpp//absl/types:span",
        "@gloop//gloop/util/status:ret_check",
    ],
)

cc_library(
    name = "prune_weights",
    hdrs = ["prune_weights.h"],
    deps = [
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/status",
        "@gloop//gloop/util/status:ret_check",
    ],
)

cc_test(
    name = "quantize_weights_test",
    srcs = [
        "quantize_weights_test.cc",
    ],
    deps = [
        ":quantize_weights",
        "//subako_nlp/testing:subako_nlp_test_main",
    ],
)

cc_test(
    name = "prune_weights_test",
    srcs = ["prune_weights_test.cc"],
    deps = [
        ":prune_weights",
        "//subako_nlp/testing:subako_nlp_test_main",
    ],
)
