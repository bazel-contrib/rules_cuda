"""GPU-independent tests of the CUDA tool launcher."""

def _launcher_test_impl(ctx):
    executable = ctx.actions.declare_file(ctx.label.name + ".sh")
    launcher = ctx.executable.launcher
    plain = ctx.executable.launcher_without_defaults
    sudo = ctx.executable.sudo_launcher
    ctx.actions.expand_template(
        template = ctx.file._script,
        output = executable,
        substitutions = {
            "%{launcher_without_defaults}": ctx.workspace_name + "/" + plain.short_path,
            "%{launcher}": ctx.workspace_name + "/" + launcher.short_path,
            "%{sudo_launcher}": ctx.workspace_name + "/" + sudo.short_path,
            "%{fake_sudo}": ctx.workspace_name + "/" + ctx.file._fake_sudo.short_path,
        },
        is_executable = True,
    )
    runfiles = ctx.runfiles(files = [launcher, plain, sudo, ctx.file._fake_sudo])
    runfiles = runfiles.merge(ctx.attr.launcher[DefaultInfo].default_runfiles)
    runfiles = runfiles.merge(ctx.attr.launcher_without_defaults[DefaultInfo].default_runfiles)
    runfiles = runfiles.merge(ctx.attr.sudo_launcher[DefaultInfo].default_runfiles)
    return [DefaultInfo(executable = executable, runfiles = runfiles)]

launcher_test = rule(
    implementation = _launcher_test_impl,
    test = True,
    attrs = {
        "launcher": attr.label(executable = True, cfg = "target", mandatory = True),
        "launcher_without_defaults": attr.label(executable = True, cfg = "target", mandatory = True),
        "sudo_launcher": attr.label(executable = True, cfg = "target", mandatory = True),
        "_fake_sudo": attr.label(default = ":fake_sudo.sh", allow_single_file = True),
        "_script": attr.label(default = ":launcher_test.sh.tpl", allow_single_file = True),
    },
)
