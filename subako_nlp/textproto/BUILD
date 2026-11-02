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
    name = "textproto_parse",
    srcs = ["textproto_parse.cc"],
    hdrs = ["textproto_parse.h"],
    deps = [
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/strings",
        "@protobuf",
        "@protobuf//src/google/protobuf/io:tokenizer",
    ],
)

cc_test(
    name = "textproto_parse_test",
    srcs = ["textproto_parse_test.cc"],
    deps = [
        ":textproto_parse",
        "//subako_nlp/testing:subako_nlp_test_main",
        "//subako_nlp/textproto/testdata:textproto_print_test_message_cc_proto",
        "@abseil-cpp//absl/status",
    ],
)

cc_library(
    name = "textproto_print",
    srcs = ["textproto_print.cc"],
    hdrs = ["textproto_print.h"],
    deps = [
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/strings",
        "@protobuf",
        "@protobuf//src/google/protobuf/io",
    ],
)

cc_test(
    name = "textproto_print_test",
    srcs = ["textproto_print_test.cc"],
    deps = [
        ":textproto_parse",
        ":textproto_print",
        "//subako_nlp/testing:subako_nlp_test_main",
        "//subako_nlp/textproto/testdata:textproto_print_test_message_cc_proto",
        "@abseil-cpp//absl/log:check",
        "@protobuf",
    ],
)
