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

"""Starlark rules for FlatBuffers."""

load("@bazel_skylib//lib:paths.bzl", "paths")
load("@rules_cc//cc:find_cc_toolchain.bzl", "find_cc_toolchain", "use_cc_toolchain")
load("@rules_cc//cc/common:cc_common.bzl", "cc_common")
load("@rules_cc//cc/common:cc_info.bzl", "CcInfo")

FlatBuffersInfo = provider(
    doc = "Encapsulates information provided by flatbuffers_library.",
    fields = {
        "direct_sources": "FlatBuffers sources (.fbs) from srcs.",
        "transitive_sources": "FlatBuffers sources (.fbs) for this and all dependent targets.",
    },
)

def _flatbuffers_library_impl(ctx):
    return [
        FlatBuffersInfo(
            direct_sources = ctx.files.srcs,
            transitive_sources = depset(
                direct = ctx.files.srcs,
                transitive = [dep[FlatBuffersInfo].transitive_sources for dep in ctx.attr.deps],
            ),
        ),
    ]

flatbuffers_library = rule(
    implementation = _flatbuffers_library_impl,
    attrs = {
        "srcs": attr.label_list(
            allow_files = [".fbs"],
            mandatory = True,
        ),
        "deps": attr.label_list(
            providers = [FlatBuffersInfo],
        ),
    },
    provides = [FlatBuffersInfo],
)

CcFlatBuffersInfo = provider(
    doc = "Internal provider passing CcInfo from aspect to cc_lite_flatbuffers_library.",
    fields = {
        "cc_info": "CcInfo provider for generated FlatBuffers C++ headers.",
    },
)

def _cc_lite_flatbuffers_aspect_impl(target, ctx):
    if CcFlatBuffersInfo in target:
        return []

    filename_suffix = ".lite.fbs"
    hdrs = [
        ctx.actions.declare_file(paths.replace_extension(src.basename, "") + filename_suffix + ".h")
        for src in target[FlatBuffersInfo].direct_sources
    ]

    include_dirs = [".", ctx.bin_dir.path, ctx.genfiles_dir.path]
    seen_roots = {"": True}
    for src in target[FlatBuffersInfo].transitive_sources.to_list():
        ws_root = src.owner.workspace_root if src.owner else ""
        if ws_root and ws_root not in seen_roots:
            seen_roots[ws_root] = True
            include_dirs.append(ws_root)
            include_dirs.append(paths.join(ctx.bin_dir.path, ws_root))
            include_dirs.append(paths.join(ctx.genfiles_dir.path, ws_root))

    args = ctx.actions.args()
    args.add("-c")
    for inc in include_dirs:
        args.add("-I", inc)
    args.add("-o", hdrs[0].dirname)
    args.add("--filename-suffix", filename_suffix)
    args.add("--cpp-static-reflection")
    args.add("--cpp-std", "c++17")
    args.add("--no-union-value-namespacing")
    args.add("--keep-prefix")
    args.add_all(target[FlatBuffersInfo].direct_sources)

    ctx.actions.run(
        executable = ctx.executable._flatc,
        inputs = target[FlatBuffersInfo].transitive_sources,
        outputs = hdrs,
        arguments = [args],
        progress_message = "Generating FlatBuffers C++ code for {0}".format(ctx.label),
        mnemonic = "FlatBuffersGenerateCpp",
    )

    cc_toolchain = find_cc_toolchain(ctx)
    feature_configuration = cc_common.configure_features(
        ctx = ctx,
        cc_toolchain = cc_toolchain,
        requested_features = ctx.features + ["parse_headers"],
        unsupported_features = ctx.disabled_features,
    )

    deps = getattr(ctx.rule.attr, "deps", [])
    compilation_contexts = [dep[CcFlatBuffersInfo].cc_info.compilation_context for dep in deps]
    compilation_contexts.extend([dep[CcInfo].compilation_context for dep in ctx.attr._deps])

    compilation_context, _ = cc_common.compile(
        name = ctx.label.name + "_lite",
        actions = ctx.actions,
        feature_configuration = feature_configuration,
        cc_toolchain = cc_toolchain,
        public_hdrs = hdrs,
        compilation_contexts = compilation_contexts,
    )

    return [
        CcFlatBuffersInfo(
            cc_info = CcInfo(
                compilation_context = compilation_context,
            ),
        ),
        OutputGroupInfo(
            srcs = depset(hdrs),
        ),
    ]

_cc_lite_flatbuffers_aspect = aspect(
    implementation = _cc_lite_flatbuffers_aspect_impl,
    attr_aspects = ["deps"],
    attrs = {
        "_flatc": attr.label(
            default = Label("@flatbuffers//:flatc"),
            executable = True,
            cfg = "exec",
        ),
        "_deps": attr.label_list(
            default = [
                Label("@flatbuffers//:runtime_cc"),
            ],
            providers = [CcInfo],
        ),
    },
    fragments = ["cpp"],
    toolchains = use_cc_toolchain(),
)

def _cc_lite_flatbuffers_library_impl(ctx):
    if len(ctx.attr.deps) != 1:
        fail("deps requires exactly one target (got %d)" % len(ctx.attr.deps))
    dep = ctx.attr.deps[0]
    return [
        dep[CcFlatBuffersInfo].cc_info,
        dep[OutputGroupInfo],
    ]

cc_lite_flatbuffers_library = rule(
    implementation = _cc_lite_flatbuffers_library_impl,
    attrs = {
        "deps": attr.label_list(
            providers = [FlatBuffersInfo],
            aspects = [_cc_lite_flatbuffers_aspect],
        ),
    },
)
