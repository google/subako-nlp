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

"""Bazel build rules for TypeScript libraries."""

def _ts_library_impl(ctx):
    prefix = ""
    if ctx.label.workspace_root:
        prefix += ctx.label.workspace_root + "/"
    if ctx.label.package:
        prefix += ctx.label.package + "/"

    outs = []
    for src in ctx.files.srcs:
        if src.is_source and src.path.startswith(prefix):
            rel_path = src.path[len(prefix):]
            out = ctx.actions.declare_file(rel_path)
            args = ctx.actions.args()
            args.add(src)
            args.add(out)
            ctx.actions.run_shell(
                inputs = [src],
                outputs = [out],
                command = 'cp -f "$1" "$2"',
                arguments = [args],
                mnemonic = "CopyTsToBin",
            )
            outs.append(out)
        else:
            outs.append(src)

    transitive = [dep[DefaultInfo].files for dep in ctx.attr.deps]
    return [DefaultInfo(files = depset(direct = outs, transitive = transitive))]

_ts_library = rule(
    implementation = _ts_library_impl,
    attrs = {
        "deps": attr.label_list(),
        "srcs": attr.label_list(allow_files = [".js", ".json", ".mjs", ".ts", ".tsx"]),
    },
)

def ts_library(
        name,
        srcs = [],
        deps = [],
        testonly = False,
        visibility = None,
        **kwargs):
    """Exposes TypeScript sources in bazel-bin and transitive deps for esbuild.

    Copying source files into the package's output directory ensures that
    external Bzlmod consumers running `aspect_rules_esbuild` receive real
    output-tree files (`is_source == False`) inside `bazel-out/*/bin` rather
    than cross-repository source files or symlinks outside the output tree.

    Args:
      name: Target name.
      srcs: TypeScript source files belonging to this library.
      deps: Transitive ts_library dependencies.
      testonly: Whether the target is restricted to test targets.
      visibility: Target visibility list.
      **kwargs: Additional ts_library attributes ignored by esbuild.
    """
    _ = kwargs
    _ts_library(
        name = name,
        srcs = srcs,
        deps = deps,
        testonly = testonly,
        visibility = visibility,
    )
