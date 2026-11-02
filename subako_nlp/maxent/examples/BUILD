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

# Sample code for the Subako NLP MaxEnt library.

load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

package(
    default_applicable_licenses = ["//subako_nlp:license"],
    default_visibility = ["//visibility:public"],
)

cc_binary(
    name = "emoticon",
    srcs = ["emoticon.cc"],
    deps = [
        "//subako_nlp/maxent:maxent_classifier",
        "//subako_nlp/maxent:maxent_classifier_data_cc_fbs",
        "//subako_nlp/maxent:maxent_example",
        "//subako_nlp/maxent:maxent_feature",
        "//subako_nlp/maxent/training:maxent_trainer",
        "//subako_nlp/maxent/training:train",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_macros",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
        "@gloop//gloop/base:init_google",
    ],
)
