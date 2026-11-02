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

# MaxEnt model tools.

load("@rules_cc//cc:cc_library.bzl", "cc_library")

package(
    default_applicable_licenses = ["//subako_nlp:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "dataset_analysis",
    srcs = ["dataset_analysis.cc"],
    hdrs = ["dataset_analysis.h"],
    deps = [
        "//subako_nlp/maxent:maxent_example",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/functional:function_ref",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
        "@gloop//gloop/util/gtl:comparator",
        "@gloop//gloop/util/gtl:iterator_adaptors",
    ],
)
