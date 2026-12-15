"""Run a target GPU binary on a separately selected device execution platform."""

def _gpu_test_impl(ctx):
    executable = ctx.actions.declare_file(ctx.label.name)
    ctx.actions.symlink(
        output = executable,
        target_file = ctx.executable.binary,
        is_executable = True,
    )
    return [DefaultInfo(
        executable = executable,
        runfiles = ctx.attr.binary[DefaultInfo].default_runfiles,
    )]

gpu_test = rule(
    implementation = _gpu_test_impl,
    test = True,
    doc = "Constrain test execution without applying device constraints to compilation.",
    attrs = {
        "binary": attr.label(
            executable = True,
            cfg = "target",
            mandatory = True,
            doc = "GPU binary compiled for the target platform on the compiler execution platform.",
        ),
    },
)
