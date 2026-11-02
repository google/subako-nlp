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
    name = "maxent_trainer",
    srcs = ["maxent_trainer.cc"],
    hdrs = ["maxent_trainer.h"],
    deps = [
        ":class_vocabulary",
        "//subako_nlp/maxent:maxent_classifier",
        "//subako_nlp/maxent:maxent_classifier_debug_data",
        "//subako_nlp/maxent:maxent_example",
        "//subako_nlp/maxent:maxent_feature",
        "//subako_nlp/structured_perceptron:feature",
        "//subako_nlp/structured_perceptron:feature_indexer",
        "//subako_nlp/structured_perceptron:feature_indexer_cc_fbs",
        "//subako_nlp/structured_perceptron:mutable_feature_indexer",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/container:inlined_vector",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/memory",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_macros",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/time",
        "@abseil-cpp//absl/types:span",
        "@flatbuffers",
        "@gloop//gloop/util/gtl:unique_array",
    ],
)

cc_library(
    name = "train",
    srcs = ["train.cc"],
    hdrs = ["train.h"],
    deps = [
        ":class_vocabulary",
        ":maxent_trainer",
        "//subako_nlp/maxent:maxent_classifier_data_cc_fbs",
        "//subako_nlp/maxent:maxent_classifier_debug_data",
        "//subako_nlp/maxent:maxent_classifier_debug_data_cc_fbs",
        "//subako_nlp/maxent:maxent_example",
        "//subako_nlp/structured_perceptron:feature_indexer_build",
        "//subako_nlp/unicode:grapheme_clusters",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/functional:function_ref",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/status:status_macros",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/synchronization",
        "@abseil-cpp//absl/time",
        "@abseil-cpp//absl/types:span",
        "@flatbuffers",
        "@gloop//gloop/base:sysinfo",
        "@gloop//gloop/base/scheduling:low-level-support",
        "@gloop//gloop/strings:ostringstream",
        "@gloop//gloop/thread/fiber/contrib/bounded_bundle",
        "@gloop//gloop/util/gtl:comparator",
        "@gloop//gloop/util/gtl:iterator_adaptors",
        "@marisa-trie//:marisa-trie",
    ],
)

cc_library(
    name = "class_vocabulary",
    hdrs = ["class_vocabulary.h"],
    deps = [
        "//subako_nlp/maxent:maxent_example",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_test(
    name = "maxent_trainer_test",
    srcs = ["maxent_trainer_test.cc"],
    deps = [
        ":maxent_trainer",
        "//subako_nlp/maxent:maxent_example",
        "//subako_nlp/maxent:maxent_feature",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/functional:function_ref",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_test(
    name = "train_test",
    srcs = ["train_test.cc"],
    deps = [
        ":maxent_trainer",
        ":train",
        "//subako_nlp/maxent:maxent_classifier",
        "//subako_nlp/maxent:maxent_classifier_data_cc_fbs",
        "//subako_nlp/maxent:maxent_example",
        "//subako_nlp/maxent:maxent_feature",
        "//subako_nlp/testing:subako_nlp_test_main",
        "@abseil-cpp//absl/functional:function_ref",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
    ],
)

cc_library(
    name = "train_eval_mode",
    hdrs = ["train_eval_mode.h"],
    deps = [
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:string_view",
    ],
)
