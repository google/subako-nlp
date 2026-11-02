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

"""Bazel build rules for JavaScript bundles and tests."""

load("@aspect_rules_esbuild//esbuild:defs.bzl", "esbuild")
load("@bazel_skylib//rules:write_file.bzl", "write_file")
load("@rules_shell//shell:sh_test.bzl", "sh_test")

def _write_default_tsconfig(name, testonly = False):
    """Generates a tsconfig.json mapping workspace and @subako_nlp imports."""
    tsconfig_out = "_" + name + "_tsconfig.json"
    pkg = native.package_name()
    depth = len(pkg.split("/")) if pkg else 0
    bin_prefix = "/".join([".."] * depth) if depth > 0 else "."
    exec_prefix = "/".join([".."] * (depth + 3))
    subako_ws_root = Label("//subako_nlp/bazel:js.bzl").workspace_root

    paths_entries = []
    if subako_ws_root:
        paths_entries.append(
            '      "subako_nlp/*": ["{}/{}/subako_nlp/*", "{}/{}/subako_nlp/*"],'.format(
                bin_prefix,
                subako_ws_root,
                exec_prefix,
                subako_ws_root,
            ),
        )
    paths_entries.append(
        '      "*": ["{}/*", "{}/*"]'.format(bin_prefix, exec_prefix),
    )

    write_file(
        name = "_" + name + "_write_tsconfig",
        out = tsconfig_out,
        testonly = testonly,
        content = [
            "{",
            '  "compilerOptions": {',
            '    "paths": {',
        ] + paths_entries + [
            "    }",
            "  }",
            "}",
            "",
        ],
    )
    return ":" + tsconfig_out

def _resolve_entry_point_impl(ctx):
    entry = ctx.file.entry_point
    if entry.is_source:
        for dep in ctx.attr.deps:
            for f in dep[DefaultInfo].files.to_list():
                if not f.is_source and f.short_path == entry.short_path:
                    return [DefaultInfo(files = depset([f]))]
    return [DefaultInfo(files = depset([entry]))]

_resolve_entry_point = rule(
    implementation = _resolve_entry_point_impl,
    attrs = {
        "deps": attr.label_list(allow_files = True),
        "entry_point": attr.label(allow_single_file = True, mandatory = True),
    },
)

def js_binary(
        name,
        srcs = [],
        deps = [],
        entry_point = None,
        visibility = None,
        **kwargs):
    """Bundles TypeScript sources into a single IIFE <name>.js file via esbuild.

    Args:
      name: Target name. Produces predeclared output <name>.js.
      srcs: Direct source files.
      deps: Transitive ts_library targets to include in the bundle.
      entry_point: Entry point TypeScript file for esbuild.
      visibility: Target visibility list.
      **kwargs: Additional js_binary attributes ignored by esbuild.
    """
    testonly = kwargs.pop("testonly", False)
    tsconfig = kwargs.pop("tsconfig", None)
    if tsconfig == None:
        tsconfig = _write_default_tsconfig(name, testonly = testonly)
    _ = kwargs
    all_srcs = list(srcs) + list(deps)
    resolved_entry = entry_point
    if entry_point != None:
        entry_target = "_" + name + "_entry"
        _resolve_entry_point(
            name = entry_target,
            testonly = testonly,
            deps = all_srcs,
            entry_point = entry_point,
        )
        resolved_entry = ":" + entry_target
    esbuild(
        name = name,
        testonly = testonly,
        srcs = all_srcs,
        entry_point = resolved_entry,
        format = "iife",
        minify = True,
        output = name + ".js",
        target = "es2022",
        tsconfig = tsconfig,
        visibility = visibility,
    )

def js_test_suite(
        name,
        test_lib = None,
        entry_point = None,
        srcs = [],
        deps = [],
        visibility = None,
        **kwargs):
    """Bundles and runs a TypeScript Jasmine unit test suite in headless Chromium.

    Args:
      name: Test target name.
      test_lib: Target containing the test TypeScript sources and dependencies.
      entry_point: Entry point TypeScript test file for esbuild.
      srcs: Additional source files.
      deps: Additional dependencies.
      visibility: Target visibility list.
      **kwargs: Additional js_test_suite attributes ignored by esbuild/sh_test.
    """
    tsconfig = kwargs.pop("tsconfig", None)
    if tsconfig == None:
        tsconfig = _write_default_tsconfig(name, testonly = True)
    _ = kwargs
    bundle_name = name + "_bundle"
    runner_name = "_" + name + "_runner.sh"
    all_srcs = list(srcs) + list(deps)
    if test_lib:
        all_srcs.append(test_lib)
    resolved_entry = entry_point
    if entry_point != None:
        entry_target = "_" + name + "_entry"
        _resolve_entry_point(
            name = entry_target,
            testonly = True,
            deps = all_srcs,
            entry_point = entry_point,
        )
        resolved_entry = ":" + entry_target

    esbuild(
        name = bundle_name,
        testonly = True,
        srcs = all_srcs,
        entry_point = resolved_entry,
        format = "iife",
        output = bundle_name + ".js",
        sourcemap = "inline",
        target = "es2022",
        tsconfig = tsconfig,
    )

    write_file(
        name = "_" + name + "_write_runner",
        out = runner_name,
        content = [
            "#!/bin/bash",
            "set -euo pipefail",
            'BUNDLE="$(realpath "$1")"',
            'HTML="${TEST_TMPDIR:-/tmp}/jasmine_test_$$.html"',
            'JASMINE_DIR="/usr/share/nodejs/jasmine-core/lib/jasmine-core"',
            'cat > "$HTML" <<EOF',
            "<!DOCTYPE html><html><head><meta charset=\"utf-8\">",
            '<script src="file://${JASMINE_DIR}/jasmine.js"></script>',
            '<script src="file://${JASMINE_DIR}/jasmine-html.js"></script>',
            '<script src="file://${JASMINE_DIR}/boot0.js"></script>',
            '<script src="file://${JASMINE_DIR}/boot1.js"></script>',
            '<script src="file://${BUNDLE}"></script>',
            "</head><body></body></html>",
            "EOF",
            'DOM="$(chromium-headless-shell --headless --no-sandbox --disable-gpu --virtual-time-budget=10000 --dump-dom "file://${HTML}")"',
            'if ! grep -Eq "jasmine-overall-result +jasmine-bar +jasmine-passed" <<< "$DOM"; then',
            '  echo "$DOM" >&2',
            "  exit 1",
            "fi",
            "",
        ],
        is_executable = True,
    )

    sh_test(
        name = name,
        srcs = [":" + runner_name],
        args = ["$(location :" + bundle_name + ".js)"],
        data = [":" + bundle_name + ".js"],
        visibility = visibility,
    )
