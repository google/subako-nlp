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

load("//subako_nlp/bazel:js.bzl", "js_binary", "js_test_suite")
load(
    "//subako_nlp/bazel:ts.bzl",
    "ts_library",
)

package(
    default_applicable_licenses = ["//subako_nlp:license"],
    default_visibility = ["//visibility:public"],
)

ts_library(
    name = "subako_nlp_text_lattice",
    srcs = ["subako-nlp-text-lattice.ts"],
)

js_binary(
    name = "subako_nlp_text_lattice_js",
    entry_point = "subako-nlp-text-lattice.ts",
    deps = [":subako_nlp_text_lattice"],
)

ts_library(
    name = "test_lib",
    testonly = True,
    srcs = [
        "subako-nlp-text-lattice_test.ts",
    ],
    deps = [
        ":subako_nlp_text_lattice",
        "//subako_nlp/text_lattice/webcomponents/subako_nlp_text_lattice/testdata",
    ],
)

js_test_suite(
    name = "test",
    entry_point = "subako-nlp-text-lattice_test.ts",
    test_lib = ":test_lib",
)

ts_library(
    name = "demo_lib",
    srcs = ["demo.ts"],
    deps = [
        ":subako_nlp_text_lattice",
        "//subako_nlp/text_lattice/webcomponents/subako_nlp_text_lattice/testdata",
    ],
)
