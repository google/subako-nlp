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

package(
    default_applicable_licenses = ["//subako_nlp:license"],
    default_testonly = 1,
    default_visibility = ["//subako_nlp:__subpackages__"],
)

cc_library(
    name = "subako_nlp_test_main",
    srcs = ["subako_nlp_test_main.cc"],
    deps = [
        "@abseil-cpp//absl/status:status_matchers",
        "@gloop//gloop/base:init_google",
        "@gloop//gloop/util/task:status_matchers",
        "@google_benchmark//:benchmark",
        "@googletest//:gtest",
        "@protobuf-matchers//protobuf-matchers",
    ],
    alwayslink = 1,
)
