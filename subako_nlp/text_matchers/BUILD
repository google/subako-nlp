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

# Parser combinator libraries for matching Unicode text.

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

package(
    default_applicable_licenses = ["//subako_nlp:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "text_matchers",
    srcs = ["text_matchers.cc"],
    hdrs = ["text_matchers.h"],
    deps = [
        "//subako_nlp/unicode:unicode_string",
        "@abseil-cpp//absl/base:core_headers",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/utility",
    ],
)

cc_test(
    name = "text_matchers_test",
    srcs = ["text_matchers_test.cc"],
    deps = [
        ":text_matchers",
        "//subako_nlp/testing:subako_nlp_test_main",
        "//subako_nlp/unicode:unicode_string",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/strings:string_view",
    ],
)

cc_library(
    name = "text_matchers_emoji",
    hdrs = ["text_matchers_emoji.h"],
    deps = [
        ":text_matchers",
        ":text_matchers_unicode",
        "@icu//icu4c/source/common:platform",
    ],
)

cc_test(
    name = "text_matchers_emoji_test",
    srcs = ["text_matchers_emoji_test.cc"],
    deps = [
        ":text_matchers",
        ":text_matchers_emoji",
        "//subako_nlp/testing:subako_nlp_test_main",
        "//subako_nlp/unicode:unicode_string",
        "@abseil-cpp//absl/log:check",
    ],
)

cc_library(
    name = "text_matchers_unicode",
    hdrs = ["text_matchers_unicode.h"],
    deps = [
        ":text_matchers",
        "@abseil-cpp//absl/strings",
        "@icu//icu4c/source/common:platform",
    ],
)
