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
    name = "mallocator",
    srcs = [],
    hdrs = ["mallocator.h"],
    deps = [
        ":freelist",
        "@abseil-cpp//absl/base:core_headers",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@gloop//gloop/util/status:ret_check",
    ],
)

cc_test(
    name = "mallocator_test",
    srcs = ["mallocator_test.cc"],
    deps = [
        ":mallocator",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/strings",
    ],
)

cc_library(
    name = "freelist",
    hdrs = ["freelist.h"],
    deps = [
        "@gloop//gloop/util/gtl:unique_array",
    ],
)

cc_test(
    name = "freelist_test",
    srcs = ["freelist_test.cc"],
    deps = [
        ":freelist",
        "//subako_nlp/testing:subako_nlp_test_main",
    ],
)
