"""Module extension helper for creating platform-specific aliases for external dependencies.

This repository rule creates alias targets for a single CUDA release that select
among platform-specific component repositories (e.g. linux-x86_64, linux-sbsa,
windows-x86_64, windows-arm64) based on the active configuration's platform.
"""

load("//cuda/private:platforms.bzl", "SUPPORTED_PLATFORMS")
load("//cuda/private:template_helper.bzl", "template_helper")
load("//cuda/private:templates/registry.bzl", "REGISTRY")

# Use REGISTRY as the source of truth for component targets
TARGET_MAPPING = REGISTRY

# Mapping from @platforms-constraint config_settings (in @rules_cuda//cuda)
# to the canonical CUDA platform they should resolve to. Covers only the
# platforms unambiguously identified by @platforms//cpu + @platforms//os
# alone. linux-sbsa and linux-aarch64 share aarch64+linux constraints and
# are routed via :is_linux_aarch64_or_sbsa to a nested alias keyed on the
# :aarch64 flag.
#
# The constraint check evaluates against the *active configuration's* platform
# (exec at cfg="exec", target otherwise) — RBE-safe and reuses Bazel's normal
# platform resolution.
#
# Adding a new platform to SUPPORTED_PLATFORMS requires three matching changes:
#   1. A new `is_<platform>` config_setting in //cuda:BUILD.bazel
#   2. If the new platform shares cpu+os with another, a disambiguation
#      mechanism (see :aarch64 and :is_linux_aarch64_or_sbsa for the
#      aarch64 case)
#   3. A new entry in this list (or in _AARCH64_FROM_FLAG below for
#      aarch64-only additions)
# Without all three, the new platform will silently fall through to
# :unsupported_cuda_platform with no diagnostic.
_AUTO_FROM_CONSTRAINT = [
    ("is_linux_x86_64", "linux-x86_64"),
    ("is_windows_x86_64", "windows-x86_64"),
    ("is_windows_arm64", "windows-arm64"),
]

# Mapping from :aarch64-flag config_settings to the aarch64-linux CUDA
# platform they resolve to. Drives the inner alias that disambiguates
# linux-sbsa (server-class ARM, discrete GPU) from linux-aarch64 (Tegra/Drive
# embedded, on-die GPU).
_AARCH64_FROM_FLAG = [
    ("aarch64_is_sbsa", "linux-sbsa"),
    ("aarch64_is_aarch64", "linux-aarch64"),
]

def _platform_target(platform, platform_repos, target_suffix, dummy_target):
    if platform in platform_repos:
        return "@{}//{}".format(platform_repos[platform], target_suffix)
    return dummy_target

def _emit_aarch64_inner_alias(build_content, alias_name, target_suffix, platform_repos, dummy_target):
    """Emit the private inner alias that disambiguates linux-sbsa vs linux-aarch64.

    Keyed on the :aarch64 flag (sbsa -> linux-sbsa, aarch64 ->
    linux-aarch64). Referenced from the outer constraint-based alias when
    the active config's platform is aarch64-linux.
    """
    build_content.append("alias(")
    build_content.append('    name = "{}",'.format(alias_name))
    build_content.append("    actual = select({")
    for setting, platform in _AARCH64_FROM_FLAG:
        build_content.append('        "@rules_cuda//cuda:{}":'.format(setting))
        build_content.append('            "{}",'.format(
            _platform_target(platform, platform_repos, target_suffix, dummy_target),
        ))
    build_content.append("    }),")
    build_content.append('    visibility = ["//visibility:private"],')
    build_content.append(")")
    build_content.append("")

def _emit_outer_constraint_alias(build_content, alias_name, target_suffix, platform_repos, dummy_target, visibility, aarch64_inner_name):
    """Emit the alias whose actual is the @platforms-constraint platform select.

    Used directly for target components and as the auto-detection fallback
    for exec components. For aarch64-linux configs, routes to the private
    :aarch64-keyed inner alias passed as aarch64_inner_name. Constraint
    check fires against the active config's platform (exec at cfg="exec",
    target otherwise) — RBE-safe.
    """
    build_content.append("alias(")
    build_content.append('    name = "{}",'.format(alias_name))
    build_content.append("    actual = select({")
    for setting, platform in _AUTO_FROM_CONSTRAINT:
        build_content.append('        "@rules_cuda//cuda:{}":'.format(setting))
        build_content.append('            "{}",'.format(
            _platform_target(platform, platform_repos, target_suffix, dummy_target),
        ))
    build_content.append('        "@rules_cuda//cuda:is_linux_aarch64_or_sbsa":')
    build_content.append('            ":{}",'.format(aarch64_inner_name))
    build_content.append('        "//conditions:default": ":unsupported_cuda_platform",')
    build_content.append("    }),")
    build_content.append('    visibility = ["{}"],'.format(visibility))
    build_content.append(")")
    build_content.append("")

def _platform_alias_repo_impl(ctx):
    """Implementation of the platform_alias_repo repository rule.

    Args:
        ctx: Repository context with component_name and platform_repos.
    """
    build_content = ["# Generated by platform_alias_repo rule", ""]
    build_content.append('load("@rules_cuda//cuda:defs.bzl", "unsupported_cuda_platform")')
    build_content.append("")

    platform_type = "exec" if ctx.attr.component_name in ["nvcc", "nvvm"] else "target"
    platform_repos = ctx.attr.platform_repos
    platforms_available = [platform for platform in SUPPORTED_PLATFORMS if platform in platform_repos]

    # Always create unsupported_cuda_platform target - it's used as the default case
    # in select() when no platform condition matches.
    build_content.append(
        'unsupported_cuda_platform(name = "unsupported_cuda_platform", component = "{}", available_platforms = {})'.format(
            ctx.attr.component_name,
            platforms_available,
        ),
    )
    build_content.append("")

    # Only generate target aliases if this component is in TARGET_MAPPING.
    if ctx.attr.component_name not in TARGET_MAPPING:
        ctx.file("BUILD.bazel", "\n".join(build_content))
        return

    for target in TARGET_MAPPING[ctx.attr.component_name]:
        # Create alias for each target with platform selection.
        # Always add conditions for ALL platforms so that builds on any platform
        # have a matching select condition. Platforms where the component doesn't
        # exist will use a dummy target.
        target_name = target if target.find("/") == -1 else target.split("/")[-1]
        target_suffix = target if target.find(":") != -1 else ":" + target
        dummy_target = template_helper.dummy_target_for(target_name)

        # Inner aarch64 disambiguation alias, shared by the target / exec
        # outer aliases when the active config's platform is aarch64-linux.
        aarch64_inner_name = "aarch64_or_sbsa_" + target_name
        _emit_aarch64_inner_alias(
            build_content,
            aarch64_inner_name,
            target_suffix,
            platform_repos,
            dummy_target,
        )

        if platform_type == "exec":
            # Outer alias: explicit --exec_platform flag wins; the default
            # branch falls through to constraint-based auto-detection in
            # the private :auto_<name> alias below.
            build_content.append("alias(")
            build_content.append('    name = "{}",'.format(target_name))
            build_content.append("    actual = select({")
            for platform in SUPPORTED_PLATFORMS:
                platform_suffix = platform.replace("-", "_")
                build_content.append(
                    '        "@rules_cuda//cuda:exec_platform_is_{}":'.format(platform_suffix),
                )
                build_content.append('            "{}",'.format(
                    _platform_target(platform, platform_repos, target_suffix, dummy_target),
                ))
            build_content.append('        "//conditions:default": ":auto_{}",'.format(target_name))
            build_content.append("    }),")
            build_content.append('    visibility = ["//visibility:public"],')
            build_content.append(")")
            build_content.append("")

            # Auto-detection fallback. Private — only the outer flag-select
            # in this same package needs to reach it.
            _emit_outer_constraint_alias(
                build_content,
                "auto_" + target_name,
                target_suffix,
                platform_repos,
                dummy_target,
                "//visibility:private",
                aarch64_inner_name,
            )
        else:
            # Target components: single outer alias keyed on @platforms
            # constraints. --platforms is the primary knob; :aarch64
            # picks the aarch64 variant in the inner alias.
            _emit_outer_constraint_alias(
                build_content,
                target_name,
                target_suffix,
                platform_repos,
                dummy_target,
                "//visibility:public",
                aarch64_inner_name,
            )

    ctx.file("BUILD.bazel", "\n".join(build_content))

platform_alias_repo = repository_rule(
    implementation = _platform_alias_repo_impl,
    attrs = {
        "component_name": attr.string(
            mandatory = True,
            doc = "Name of the component",
        ),
        "platform_repos": attr.string_dict(
            default = {},
            doc = "Dictionary mapping canonical CUDA platform names to concrete component repository names.",
        ),
    },
)

def _version_alias_repo_impl(ctx):
    """Generate a public `@cuda_<component>` repo selecting across declared versions."""
    component_name = ctx.attr.component_name
    version_repos = ctx.attr.version_repos
    versions = ctx.attr.versions
    default_version = ctx.attr.default_version

    build_content = [
        "# Generated by version_alias_repo rule",
        "",
        'package(default_visibility = ["//visibility:public"])',
        "",
    ]

    if len(versions) > 1:
        for version in versions:
            build_content.append(
                'config_setting(name = "toolkit_version_is_{}", flag_values = {{"@rules_cuda//cuda:version": "{}"}})'.format(
                    version.replace(".", "_").replace("-", "_"),
                    version,
                ),
            )
        build_content.append("")

    for target in TARGET_MAPPING.get(component_name, []):
        target_name = target if target.find("/") == -1 else target.split("/")[-1]
        target_suffix = target if target.find(":") != -1 else ":" + target
        dummy_target = template_helper.dummy_target_for(target_name)

        if len(versions) == 1:
            repo = version_repos.get(default_version)
            actual = "{}//{}".format(repo, target_suffix) if repo else dummy_target
            build_content.append('alias(name = "{}", actual = "{}")'.format(target_name, actual))
        else:
            lines = [
                "alias(",
                '    name = "{}",'.format(target_name),
                "    actual = select({",
            ]
            for version in versions:
                repo = version_repos.get(version)
                actual = "{}//{}".format(repo, target_suffix) if repo else dummy_target
                lines.append('        ":toolkit_version_is_{}": "{}",'.format(
                    version.replace(".", "_").replace("-", "_"),
                    actual,
                ))
            default_repo = version_repos.get(default_version)
            default_actual = "{}//{}".format(default_repo, target_suffix) if default_repo else dummy_target
            lines.extend([
                '        "//conditions:default": "{}",'.format(default_actual),
                "    }),",
                ")",
            ])
            build_content.append("\n".join(lines))

    ctx.file("BUILD.bazel", "\n".join(build_content) + "\n")

version_alias_repo = repository_rule(
    implementation = _version_alias_repo_impl,
    attrs = {
        "component_name": attr.string(
            mandatory = True,
            doc = "Name of the component",
        ),
        "version_repos": attr.string_dict(
            default = {},
            doc = "Dictionary mapping CUDA versions to per-version component repositories (with leading '@').",
        ),
        "versions": attr.string_list(
            mandatory = True,
            doc = "Sorted list of declared CUDA Toolkit versions.",
        ),
        "default_version": attr.string(
            mandatory = True,
            doc = "Default CUDA Toolkit version used when @rules_cuda//cuda:version is empty.",
        ),
    },
)
