"""Executable wrapper for running a CUDA toolkit command-line tool from its toolkit."""

def _runfiles_path(ctx, file):
    if file.short_path.startswith("../"):
        return file.short_path[3:]
    return ctx.workspace_name + "/" + file.short_path

def _shell_quote(value):
    return "'" + value.replace("'", "'\"'\"'") + "'"

def _cuda_tool_launcher_impl(ctx):
    binaries = ctx.attr.tool[DefaultInfo].files.to_list()
    if len(binaries) != 1:
        fail("{} was not found. Install it in the local CUDA toolkit, or include the '{}' component in cuda.redist_json.".format(ctx.attr.tool_name, ctx.attr.component))
    executable = ctx.actions.declare_file(ctx.label.name)
    path_tools = []
    for dep in ctx.attr.path_tools:
        files = dep[DefaultInfo].files.to_list()
        if len(files) != 1:
            fail("path_tools must each provide exactly one executable; check the configured CUDA components")
        path_tools.append(files[0])
    ctx.actions.expand_template(
        template = ctx.file._template,
        output = executable,
        substitutions = {
            "%{sudo}": "true" if ctx.attr.sudo else "false",
            "%{path_setup}": "\n".join([
                'export PATH="$(dirname "$(rlocation {})"):$PATH"'.format(_shell_quote(_runfiles_path(ctx, tool)))
                for tool in path_tools
            ]),
            "%{default_args}": " ".join([_shell_quote(arg) for arg in ctx.attr.default_args]),
            "%{tool}": _runfiles_path(ctx, binaries[0]),
        },
        is_executable = True,
    )
    runfiles = ctx.runfiles()
    for dep in ctx.attr.data + ctx.attr.path_tools + [ctx.attr.tool, ctx.attr._runfiles]:
        runfiles = runfiles.merge(ctx.runfiles(transitive_files = dep[DefaultInfo].files))
        runfiles = runfiles.merge(dep[DefaultInfo].default_runfiles)
    return [DefaultInfo(executable = executable, runfiles = runfiles)]

cuda_tool_launcher = rule(
    implementation = _cuda_tool_launcher_impl,
    executable = True,
    attrs = {
        "component": attr.string(
            doc = "The cuda.redist_json component that provides the tool, for the error message.",
            mandatory = True,
        ),
        "data": attr.label_list(
            allow_files = True,
            doc = "Files the tool needs beside its executable.",
        ),
        "default_args": attr.string_list(
            doc = "Arguments placed before those given on the command line.",
        ),
        "path_tools": attr.label_list(
            allow_files = True,
            doc = "Single-executable dependencies whose runfiles directories are prepended to PATH.",
        ),
        "sudo": attr.bool(
            doc = "Explicitly invoke the tool and application with sudo -E. Sudo environment filtering still applies; tests require noninteractive authorization.",
        ),
        "tool": attr.label(
            allow_files = True,
            doc = "A filegroup containing exactly the tool's executable.",
            mandatory = True,
        ),
        "tool_name": attr.string(mandatory = True),
        "_runfiles": attr.label(default = "@bazel_tools//tools/bash/runfiles"),
        "_template": attr.label(default = ":launcher.sh.tpl", allow_single_file = True),
    },
)
