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
    name = "int_decode",
    srcs = ["int_decode.cc"],
    hdrs = ["int_decode.h"],
    deps = [
        "@abseil-cpp//absl/base:nullability",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/strings",
        "@gloop//gloop/util/gtl:iterator_range",
    ],
)

cc_library(
    name = "int_encode",
    srcs = ["int_encode.cc"],
    hdrs = ["int_encode.h"],
    deps = [
        "@abseil-cpp//absl/functional:function_ref",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_macros",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/types:span",
        "@gloop//gloop/util/status:ret_check",
    ],
)

cc_library(
    name = "varint_uint8_splitter",
    hdrs = ["varint_uint8_splitter.h"],
    deps = [
        ":int_decode",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/strings",
    ],
)

cc_test(
    name = "int_encoding_test",
    srcs = ["int_encoding_test.cc"],
    deps = [
        ":int_decode",
        ":int_encode",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/strings:string_view",
        "@abseil-cpp//absl/types:span",
        "@gloop//gloop/util/random:shared_bit_gen",
    ],
)

cc_test(
    name = "varint_uint8_splitter_test",
    srcs = ["varint_uint8_splitter_test.cc"],
    deps = [
        ":int_encode",
        ":varint_uint8_splitter",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:string_view",
    ],
)

cc_library(
    name = "elias_fano_validation",
    srcs = ["elias_fano_validation.cc"],
    hdrs = ["elias_fano_validation.h"],
    deps = [
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:string_view",
        "@abseil-cpp//absl/types:span",
        "@gloop//gloop/util/coding/elias_fano:coding",
        "@gloop//gloop/util/coding/elias_fano:options",
    ],
)

cc_test(
    name = "elias_fano_validation_test",
    srcs = ["elias_fano_validation_test.cc"],
    deps = [
        ":elias_fano_validation",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/types:span",
        "@gloop//gloop/util/coding/elias_fano:coding",
        "@gloop//gloop/util/coding/elias_fano:options",
    ],
)
