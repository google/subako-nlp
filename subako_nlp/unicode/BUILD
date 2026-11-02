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
    name = "icu_edits",
    srcs = ["icu_edits.cc"],
    hdrs = ["icu_edits.h"],
    deps = [
        "@abseil-cpp//absl/base:core_headers",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_macros",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@icu//icu4c/source/common:platform",
    ],
)

cc_test(
    name = "icu_edits_test",
    srcs = ["icu_edits_test.cc"],
    deps = [
        ":icu_edits",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/status",
        "@icu//icu4c/source/common:platform",
    ],
)

cc_library(
    name = "re2_tracked_rewrite",
    srcs = ["re2_tracked_rewrite.cc"],
    hdrs = ["re2_tracked_rewrite.h"],
    deps = [
        ":icu_edits",
        ":utf8_decode",
        "@abseil-cpp//absl/functional:function_ref",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_macros",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
        "@icu//icu4c/source/common:platform",
        "@re2",
    ],
)

cc_test(
    name = "re2_tracked_rewrite_test",
    srcs = ["re2_tracked_rewrite_test.cc"],
    deps = [
        ":icu_edits",
        ":re2_tracked_rewrite",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_macros",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
        "@icu//icu4c/source/common:platform",
        "@re2",
    ],
)

cc_library(
    name = "unicode_string",
    srcs = ["unicode_string.cc"],
    hdrs = ["unicode_string.h"],
    deps = [
        ":utf8_decode",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/memory",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_macros",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
        "@gloop//gloop/util/gtl:unique_array",
    ],
)

cc_library(
    name = "utf8_normalize",
    srcs = ["utf8_normalize.cc"],
    hdrs = ["utf8_normalize.h"],
    deps = [
        "@abseil-cpp//absl/base:nullability",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_builder",
        "@abseil-cpp//absl/status:status_macros",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:source_location",
        "@icu//icu4c/source/common:platform",
    ],
)

cc_library(
    name = "utf8_fold_case",
    srcs = ["utf8_fold_case.cc"],
    hdrs = ["utf8_fold_case.h"],
    deps = [
        "@abseil-cpp//absl/base:core_headers",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/strings",
        "@icu//icu4c/source/common:platform",
    ],
)

cc_library(
    name = "utf8_decode",
    srcs = ["utf8_decode.cc"],
    hdrs = ["utf8_decode.h"],
    deps = [
        "@abseil-cpp//absl/base:core_headers",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_macros",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
    ],
)

cc_library(
    name = "utf8_code_point_iterator",
    srcs = ["utf8_code_point_iterator.cc"],
    hdrs = ["utf8_code_point_iterator.h"],
    deps = [
        ":utf8_decode",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
    ],
)

cc_library(
    name = "utf8_segment_by_predicate_iterator",
    srcs = ["utf8_segment_by_predicate_iterator.cc"],
    hdrs = ["utf8_segment_by_predicate_iterator.h"],
    deps = [
        ":utf8_decode",
        "@abseil-cpp//absl/functional:function_ref",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/strings",
    ],
)

cc_library(
    name = "strip",
    srcs = ["strip.cc"],
    hdrs = ["strip.h"],
    deps = [
        ":utf8_code_point_iterator",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/functional:function_ref",
        "@abseil-cpp//absl/strings",
    ],
)

cc_library(
    name = "utf8_encode",
    srcs = ["utf8_encode.cc"],
    hdrs = ["utf8_encode.h"],
    deps = [
        ":utf8_decode",
        "@abseil-cpp//absl/base:core_headers",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_library(
    name = "grapheme_clusters",
    srcs = ["grapheme_clusters.cc"],
    hdrs = ["grapheme_clusters.h"],
    deps = [
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
        "@gloop//gloop/util/gtl:unique_array",
        "@libunibreak//:graphemebreak",
        "@libunibreak//:unibreak_base",
    ],
)

cc_test(
    name = "grapheme_clusters_test",
    srcs = ["grapheme_clusters_test.cc"],
    deps = [
        ":grapheme_clusters",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/strings:string_view",
        "@abseil-cpp//absl/types:span",
        "@gloop//gloop/util/gtl:unique_array",
    ],
)

cc_test(
    name = "unicode_string_test",
    srcs = ["unicode_string_test.cc"],
    deps = [
        ":unicode_string",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_test(
    name = "utf8_decode_test",
    srcs = ["utf8_decode_test.cc"],
    deps = [
        ":utf8_decode",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/strings:string_view",
    ],
)

cc_test(
    name = "utf8_code_point_iterator_test",
    srcs = ["utf8_code_point_iterator_test.cc"],
    deps = [
        ":utf8_code_point_iterator",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings:string_view",
    ],
)

cc_test(
    name = "utf8_decode_benchmark",
    srcs = ["utf8_decode_benchmark.cc"],
    deps = [
        ":utf8_decode",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/strings:string_view",
    ],
)

cc_test(
    name = "utf8_code_point_iterator_benchmark",
    srcs = ["utf8_code_point_iterator_benchmark.cc"],
    deps = [
        ":utf8_code_point_iterator",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/strings:string_view",
    ],
)

cc_test(
    name = "utf8_segment_by_predicate_iterator_test",
    srcs = ["utf8_segment_by_predicate_iterator_test.cc"],
    deps = [
        ":utf8_segment_by_predicate_iterator",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/strings",
    ],
)

cc_test(
    name = "strip_test",
    srcs = ["strip_test.cc"],
    deps = [
        ":strip",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/strings",
    ],
)

cc_test(
    name = "utf8_normalize_test",
    srcs = ["utf8_normalize_test.cc"],
    deps = [
        ":icu_edits",
        ":utf8_normalize",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@icu//icu4c/source/common:platform",
    ],
)

cc_test(
    name = "utf8_fold_case_test",
    srcs = ["utf8_fold_case_test.cc"],
    deps = [
        ":icu_edits",
        ":utf8_fold_case",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/strings",
        "@icu//icu4c/source/common:platform",
    ],
)

cc_test(
    name = "utf8_encode_test",
    srcs = ["utf8_encode_test.cc"],
    deps = [
        ":utf8_decode",
        ":utf8_encode",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/strings",
    ],
)

cc_library(
    name = "truncate_string",
    srcs = ["truncate_string.cc"],
    hdrs = ["truncate_string.h"],
    deps = [
        ":utf8_decode",
        "@abseil-cpp//absl/strings",
        "@gloop//gloop/util/gtl:value_or_die",
    ],
)

cc_test(
    name = "truncate_string_test",
    srcs = ["truncate_string_test.cc"],
    deps = [
        ":truncate_string",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/strings",
    ],
)

cc_library(
    name = "normalize_prose_whitespace",
    srcs = ["normalize_prose_whitespace.cc"],
    hdrs = ["normalize_prose_whitespace.h"],
    deps = [
        ":icu_edits",
        ":utf8_decode",
        "@abseil-cpp//absl/base:nullability",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_macros",
        "@abseil-cpp//absl/strings",
        "@icu//icu4c/source/common:platform",
    ],
)

cc_test(
    name = "normalize_prose_whitespace_test",
    srcs = ["normalize_prose_whitespace_test.cc"],
    deps = [
        ":icu_edits",
        ":normalize_prose_whitespace",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@icu//icu4c/source/common:platform",
    ],
)
