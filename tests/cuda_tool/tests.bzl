"""GPU-independent tests of the CUDA tool launcher."""

def _launcher_test_impl(ctx):
    executable = ctx.actions.declare_file(ctx.label.name + ".sh")
    launcher = ctx.executable.launcher
    plain = ctx.executable.launcher_without_defaults
    ctx.actions.expand_template(
        template = ctx.file._script,
        output = executable,
        substitutions = {
            "%{launcher_without_defaults}": ctx.workspace_name + "/" + plain.short_path,
            "%{launcher}": ctx.workspace_name + "/" + launcher.short_path,
        },
        is_executable = True,
    )
    runfiles = ctx.runfiles(files = [launcher, plain])
    runfiles = runfiles.merge(ctx.attr.launcher[DefaultInfo].default_runfiles)
    runfiles = runfiles.merge(ctx.attr.launcher_without_defaults[DefaultInfo].default_runfiles)
    return [DefaultInfo(executable = executable, runfiles = runfiles)]

launcher_test = rule(
    implementation = _launcher_test_impl,
    test = True,
    attrs = {
        "launcher": attr.label(executable = True, cfg = "target", mandatory = True),
        "launcher_without_defaults": attr.label(executable = True, cfg = "target", mandatory = True),
        "_script": attr.label(default = ":launcher_test.sh.tpl", allow_single_file = True),
    },
)
