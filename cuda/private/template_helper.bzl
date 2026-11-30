load("//cuda/private:redist_json_helper.bzl", "redist_json_helper")
load("//cuda/private:templates/registry.bzl", "REGISTRY")

def _to_forward_slash(s):
    return s.replace("\\", "/")

def _is_linux(ctx):
    return ctx.os.name.startswith("linux")

def _is_windows(ctx):
    return ctx.os.name.lower().startswith("windows")

def _expand_template(repository_ctx, tpl_label, substitutions):
    template_content = "# Generated from fragment " + str(tpl_label) + "\n"
    template_content += repository_ctx.read(tpl_label)

    for k, v in substitutions.items():
        template_content = template_content.replace(k, v)
    return template_content

def _version_label(version):
    return version.replace(".", "_").replace("-", "_")

def _expand_lctk_cuda(repository_ctx, components):
    tpl_label = Label("//cuda/private:templates/BUILD.lctk_cuda")
    substitutions = {
        "%{component_name}": "cuda",
    }
    return _expand_template(repository_ctx, tpl_label, substitutions = substitutions)

def _expand_dctk_cuda(repository_ctx, components):
    tpl_label = Label("//cuda/private:templates/BUILD.dctk_cuda")

    # Filter out components with empty REGISTRY entries
    valid_components = [comp for comp in components.keys() if len(REGISTRY[comp]) > 0]

    all_files_srcs_line = [comp + "_all_files" for comp in valid_components]
    all_files_srcs_line = "srcs = " + repr(all_files_srcs_line)

    license_srcs_line = [comp + "_license" for comp in valid_components]
    license_srcs_line = "srcs = " + repr(license_srcs_line)

    headers_deps_line = [comp + "_headers" for comp in valid_components]
    headers_deps_line = "deps = " + repr(headers_deps_line)

    substitutions = {
        "# %{dctk_cuda_all_files_srcs_line}": all_files_srcs_line,
        "# %{dctk_cuda_license_srcs_line}": license_srcs_line,
        "# %{dctk_cuda_headers_deps_line}": headers_deps_line,
    }
    return _expand_template(repository_ctx, tpl_label, substitutions = substitutions)

# Components with nonstandard include roots declare their own headers target.
# Suppress BUILD.dctk_comp's generic target to avoid duplicate declarations.
_COMPONENTS_DECLARING_OWN_HEADERS = ["cccl", "sanitizer"]

def _expand_dctk_component(repository_ctx, component):
    tpl_label = Label("//cuda/private:templates/BUILD.dctk_comp")
    substitutions = {
        "%{component_name}": component,
        "%{dctk_comp_generic_headers}": repr(
            [] if component in _COMPONENTS_DECLARING_OWN_HEADERS else [None],
        ),
    }
    return _expand_template(repository_ctx, tpl_label, substitutions = substitutions)

def _component_owns_cuda_repo_alias(component, target, components):
    if target == "culibos_a" and "culibos" in components:
        return component == "culibos"
    if target in ["cicc", "libdevice", "libdevice.10.bc"] and "nvvm" in components:
        return component == "nvvm"
    return True

def _generate_build_impl(repository_ctx, libpath, components, is_cuda_repo, is_deliverable):
    # stitch template fragment
    fragments = [
        Label("//cuda/private:templates/BUILD.cuda_shared"),
        Label("//cuda/private:templates/BUILD.cuda_build_setting"),
    ]
    if is_cuda_repo and not is_deliverable:  # generate `@cuda//BUILD` for local host CTK
        fragments.append(_expand_lctk_cuda(repository_ctx, components))
        fragments.extend([Label("//cuda/private:templates/BUILD.{}".format(c)) for c in components])
    elif is_cuda_repo and is_deliverable:  # generate `@cuda//BUILD` for CTK with deliverables
        fragments.append(_expand_dctk_cuda(repository_ctx, components))
    elif not is_cuda_repo and is_deliverable:  # generate `@cuda_<component>//BUILD` for a deliverable
        if len(components) != 1:
            fail("one deliverable at a time")
        comp = components.keys()[0]
        fragments.append(_expand_dctk_component(repository_ctx, comp))
        fragments.append(Label("//cuda/private:templates/BUILD.{}".format(comp)))
        if comp == "nvcc":
            fragments.append(Label("//cuda/private:templates/BUILD.nvvm"))
    else:
        fail("unreachable")

    template_content = []
    if not is_cuda_repo or not is_deliverable:
        # Only components and local toolkits evaluate version-dependent fragments.
        template_content.append('load("//:defs.bzl", "any_or_first", "if_cuda_clang", "if_cuda_toolkit_version_ge", "if_deliverable_cuda_toolkit", "if_local_cuda_toolkit")')
    for frag in fragments:
        if type(frag) == type(""):
            template_content.append(frag)
        else:
            template_content.append("# Generated from fragment " + str(frag))
            template_content.append(repository_ctx.read(frag))

    if is_cuda_repo and is_deliverable:  # generate `@cuda//BUILD` for CTK with deliverables
        for comp in components:
            for target in REGISTRY[comp]:
                if not _component_owns_cuda_repo_alias(comp, target, components):
                    continue
                repo = components[comp]
                line = 'alias(name = "{target}", actual = "{repo}//:{target}")'.format(target = target, repo = repo)
                template_content.append(line)

            # add an empty line to separate aliased targets from different components
            template_content.append("")

    template_content = "\n".join(template_content)

    template_path = repository_ctx.path("BUILD.tpl")
    repository_ctx.file(template_path, content = template_content, executable = False)

    substitutions = {
        "%{component_name}": "cuda" if is_cuda_repo else components.keys()[0],
        "%{libpath}": libpath,
    }
    repository_ctx.template("BUILD", template_path, substitutions = substitutions, executable = False)

def _generate_build(repository_ctx, libpath, components = None, is_cuda_repo = True, is_deliverable = False):
    """Generate `@cuda//BUILD` or `@cuda_<component>//BUILD`

    Notes:
        - is_cuda_repo==False and is_deliverable==False is an error
        - is_cuda_repo==True  and is_deliverable==False generate `@cuda//BUILD` for local host CTK
        - is_cuda_repo==True  and is_deliverable==True  generate `@cuda//BUILD` for CTK with deliverables
        - is_cuda_repo==False and is_deliverable==True  generate `@cuda_<component>//BUILD` for a deliverable

    Args:
        repository_ctx: repository_ctx
        libpath: substitution of %{libpath}
        components: dict[str, str], the components of CTK to be included, mapped to the repo names for the components
        is_cuda_repo: See Notes, True for @cuda generation, False for @cuda_<component> generation.
        is_deliverable: See Notes
    """

    if is_cuda_repo and not is_deliverable:
        if components == None:
            components = [c for c in REGISTRY if len(REGISTRY[c]) > 0]
        else:
            for c in components:
                if c not in REGISTRY:
                    fail("{} is not a valid component")

    _generate_build_impl(repository_ctx, libpath, components, is_cuda_repo, is_deliverable)

# Targets a generated `@cuda` repo defines besides the REGISTRY ones.
_CUDA_REPO_TARGETS = ["cuda_all_files", "cuda_device_runtime_static_libs", "cuda_headers", "cuda_license"]

_DUMMY_TARGETS = {
    "nvcc": "@rules_cuda//cuda/dummy:nvcc",
    "nvlink": "@rules_cuda//cuda/dummy:nvlink",
    "ptxas": "@rules_cuda//cuda/dummy:ptxas",
    "bin2c": "@rules_cuda//cuda/dummy:bin2c",
    "fatbinary": "@rules_cuda//cuda/dummy:fatbinary",
    "cicc": "@rules_cuda//cuda/dummy:cicc",
    "link.stub": "@rules_cuda//cuda/dummy:link.stub",
    "compiler_root": "@rules_cuda//cuda/dummy:link.stub",
    "libdevice": "@rules_cuda//cuda/dummy:libdevice.10.bc",
    "libdevice.10.bc": "@rules_cuda//cuda/dummy:libdevice.10.bc",
}

def _dummy_target_for(target):
    return _DUMMY_TARGETS.get(target, "@rules_cuda//cuda/dummy:dummy")

def _generate_facade_build(repository_ctx):
    """Generate `@cuda//BUILD` for a version-selecting redistribution facade.

    Every exposed target routes to the selected release's implementation
    repository when that release provides it, and falls back to a dummy target
    otherwise.
    """
    toolchain_repositories = repository_ctx.attr.toolchain_repositories
    toolchain_components = repository_ctx.attr.toolchain_components
    default_version = repository_ctx.attr.version
    versions = sorted(toolchain_repositories.keys())

    targets_by_version = {}
    all_targets = {}
    for version in versions:
        version_targets = {target: True for target in _CUDA_REPO_TARGETS}
        for comp in toolchain_components.get(version, []):
            for target in REGISTRY[comp]:
                version_targets[target] = True
        targets_by_version[version] = version_targets
        for target in version_targets:
            all_targets[target] = True

    fragments = [
        Label("//cuda/private:templates/BUILD.cuda_shared"),
        Label("//cuda/private:templates/BUILD.cuda_build_setting"),
    ]
    template_content = []
    for frag in fragments:
        template_content.append("# Generated from fragment " + str(frag))
        template_content.append(repository_ctx.read(frag))

    if len(versions) > 1:
        template_content.extend([
            'config_setting(name = "toolkit_version_is_{}", flag_values = {{"@rules_cuda//cuda:version": "{}"}})'.format(
                _version_label(version),
                version,
            )
            for version in versions
        ])
        template_content.append("")

    for target in sorted(all_targets.keys()):
        if len(versions) == 1:
            repo = toolchain_repositories[default_version]
            template_content.append('alias(name = "{}", actual = "{}//:{}")'.format(target, repo, target))
        else:
            lines = [
                "alias(",
                '    name = "{}",'.format(target),
                "    actual = select({",
            ]
            for version in versions:
                if target in targets_by_version[version]:
                    actual = "{}//:{}".format(toolchain_repositories[version], target)
                else:
                    actual = _dummy_target_for(target)
                lines.append('        ":toolkit_version_is_{}": "{}",'.format(_version_label(version), actual))
            if target in targets_by_version[default_version]:
                default_actual = "{}//:{}".format(toolchain_repositories[default_version], target)
            else:
                default_actual = _dummy_target_for(target)
            lines.extend([
                '        "//conditions:default": "{}",'.format(default_actual),
                "    }),",
                ")",
            ])
            template_content.append("\n".join(lines))

    repository_ctx.file("BUILD", content = "\n".join(template_content) + "\n", executable = False)

def _generate_disabled_build(repository_ctx):
    """Generate `@cuda//BUILD` when no CUDA Toolkit is found

    Besides the targets the disabled toolchain needs, it declares an incompatible
    placeholder for every other target an enabled `@cuda` exposes, so `select()`
    branches naming them still load in `bazel query`.

    Args:
        repository_ctx: repository_ctx
    """
    content = repository_ctx.read(Label("//cuda/private:templates/BUILD.cuda_disabled"))
    names = {name: None for name in _CUDA_REPO_TARGETS}
    for targets in REGISTRY.values():
        for name in targets:
            names[name] = None
    placeholders = sorted([name for name in names if 'name = "{}"'.format(name) not in content])
    lines = [
        content,
        "# Placeholders for the targets an enabled @cuda repo exposes.",
        "[",
        "    filegroup(",
        "        name = name,",
        "        srcs = [],",
        "        target_compatible_with = [\"@platforms//:incompatible\"],",
        "    )",
        "    for name in [",
    ] + ['        "{}",'.format(name) for name in placeholders] + [
        "    ]",
        "]",
        "",
    ]
    repository_ctx.file("BUILD", content = "\n".join(lines), executable = False)

def _generate_defs_bzl(repository_ctx, version_major, version_minor, is_local_ctk):
    tpl_label = Label("//cuda/private:templates/defs.bzl.tpl")
    substitutions = {
        "%{version_major}": str(version_major),
        "%{version_minor}": str(version_minor),
        "%{is_local_ctk}": str(is_local_ctk),
    }
    repository_ctx.template("defs.bzl", tpl_label, substitutions = substitutions, executable = False)

def _generate_redist_bzl(repository_ctx, component_specs, redist_version):
    """Generate `@rules_cuda_redist_json//:redist.bzl`

    Args:
        repository_ctx: repository_ctx
        component_specs: list of dict, dict keys are component_name, urls, sha256, strip_prefix and version
        redist_version: str
    """

    rules_cuda_components_body = []
    mapping = {}

    component_tpl = """cuda_component(
        name = "{repo_name}",
        component_name = "{component_name}",
        descriptive_name = "{descriptive_name}",
        sha256 = {sha256},
        strip_prefix = {strip_prefix},
        urls = {urls},
        version = "{version}",
        toolkit_version = "{toolkit_version}",
    )"""

    for spec in component_specs:
        repo_name = redist_json_helper.get_repo_name(repository_ctx, spec)

        rules_cuda_components_body.append(
            component_tpl.format(
                repo_name = repo_name,
                component_name = spec["component_name"],
                descriptive_name = spec["descriptive_name"],
                sha256 = repr(spec["sha256"]),
                strip_prefix = repr(spec["strip_prefix"]),
                urls = repr(spec["urls"]),
                version = spec["version"],
                toolkit_version = redist_version,
            ),
        )
        mapping[spec["component_name"]] = "@" + repo_name

    tpl_label = Label("//cuda/private:templates/redist.bzl.tpl")
    substitutions = {
        "%{rules_cuda_components_body}": "\n\n    ".join(rules_cuda_components_body),
        "%{components_mapping}": repr(mapping),
        "%{version}": redist_version,
    }
    repository_ctx.template("redist.bzl", tpl_label, substitutions = substitutions, executable = False)

def _generate_toolchain_build(repository_ctx, cuda):
    compiler_files = ["//:compiler_deps"]
    if cuda.cicc_label != None:
        compiler_files.append(cuda.cicc_label)
    if cuda.libdevice_label != None:
        compiler_files.append(cuda.libdevice_label)
    compiler_files_line = "compiler_files = " + repr(compiler_files) + ","
    device_runtime_static_libs_line = "device_runtime_static_libs = " + repr(cuda.device_runtime_static_libs_labels) + ","

    substitutions = {
        "# %{compiler_files_line}": compiler_files_line,
        "# %{device_runtime_static_libs_line}": device_runtime_static_libs_line,
        "%{cuda_path}": _to_forward_slash(cuda.path) if cuda.path else "cuda-not-found",
        "%{cuda_version}": "{}.{}".format(cuda.version_major, cuda.version_minor),
        "# %{nvcc_version_major_line}": "nvcc_version_major = {},".format(cuda.nvcc_version_major),
        "# %{nvcc_version_minor_line}": "nvcc_version_minor = {},".format(cuda.nvcc_version_minor),
        "%{nvcc_label}": cuda.nvcc_label,
        "%{nvlink_label}": cuda.nvlink_label,
        "%{link_stub_label}": cuda.link_stub_label,
        "%{bin2c_label}": cuda.bin2c_label,
        "%{fatbinary_label}": cuda.fatbinary_label,
        "%{ptxas_label}": cuda.ptxas_label,
        "%{env_tmp}": _to_forward_slash(repository_ctx.os.environ.get("TMP", repository_ctx.os.environ.get("TEMP", ""))),
    }
    if cuda.cicc_label:
        substitutions["# %{cicc_line}"] = "cicc = " + repr(cuda.cicc_label)
    if cuda.libdevice_label:
        substitutions["# %{libdevice_line}"] = "libdevice = " + repr(cuda.libdevice_label)

    if cuda.path != None:
        _generate_local_toolchain_build(repository_ctx, substitutions)
    else:
        _generate_redist_toolchain_build(repository_ctx, substitutions)

def _generate_local_toolchain_build(repository_ctx, substitutions):
    tpl_label = Label(
        "//cuda/private:templates/BUILD.toolchain_" +
        ("nvcc" if _is_linux(repository_ctx) else "nvcc_msvc"),
    )
    repository_ctx.template("toolchain/BUILD", tpl_label, substitutions = substitutions, executable = False)

def _generate_redist_toolchain_build(repository_ctx, substitutions):
    # Generate toolchain/nvcc and toolchain/nvcc_msvc packages, with aliases
    # in toolchain/BUILD preserving the Linux, Windows, and host-default labels.
    aliases = {"cuda-toolkit": "//toolchain/nvcc:cuda-toolkit"}
    for os, compiler in [("linux", "nvcc"), ("windows", "nvcc_msvc")]:
        repository_ctx.template(
            "toolchain/{}/BUILD".format(compiler),
            Label("//cuda/private:templates/BUILD.toolchain_" + compiler),
            substitutions = substitutions,
            executable = False,
        )
        for suffix in ["", "-config", "-toolchain"]:
            aliases["nvcc-" + os + suffix] = "//toolchain/{}:nvcc-local{}".format(compiler, suffix)
    aliases["nvcc-local-toolchain"] = ":nvcc-linux-toolchain" if _is_linux(repository_ctx) else ":nvcc-windows-toolchain"
    repository_ctx.file(
        "toolchain/BUILD",
        content = "\n\n".join([
            "alias(name = {}, actual = {}, visibility = [{}])".format(
                repr(name),
                repr(actual),
                repr("//visibility:public" if name.endswith("-toolchain") else "//visibility:private"),
            )
            for name, actual in aliases.items()
        ]) + "\n",
        executable = False,
    )

def _generate_toolchain_clang_build(repository_ctx, cuda, clang_path_or_label):
    tpl_label = Label("//cuda/private:templates/BUILD.toolchain_clang")
    compiler_attr_line = ""
    clang_path_for_subst = ""
    clang_label_for_subst = ""

    compiler_use_cc_toolchain_env = repository_ctx.os.environ.get("CUDA_COMPILER_USE_CC_TOOLCHAIN", "false")
    if compiler_use_cc_toolchain_env == "true":
        compiler_attr_line = "compiler_use_cc_toolchain = True,"
    elif clang_path_or_label != None and (clang_path_or_label.startswith("//") or clang_path_or_label.startswith("@")):
        # Use compiler_label
        compiler_attr_line = 'compiler_label = "%{{clang_label}}",'
        clang_label_for_subst = clang_path_or_label
    else:
        # Use compiler_executable
        compiler_attr_line = 'compiler_executable = "%{{clang_path}}",'
        clang_path_for_subst = _to_forward_slash(clang_path_or_label) if clang_path_or_label else "cuda-clang-path-not-found"

    compiler_attr_line = compiler_attr_line.format(
        clang_label = "%{clang_label}",
        clang_path = "%{clang_path}",
    )

    compiler_files = []
    cuda_path_for_subst = ""
    cuda_h_line = ""
    if cuda.path:  # local installation
        compiler_files.append("//:compiler_deps")
        cuda_path_for_subst = _to_forward_slash(cuda.path)
    elif repository_ctx.attr.components_mapping:  # scattered components
        cuda_h_line = 'cuda_h = "//:cuda.h",'
        compiler_files.extend([
            "//:nvcc_all_files",
            "//:cccl_all_files",
            "//:cudart_all_files",
            "//:curand_all_files",
        ])
        if int(cuda.version_major) >= 13:
            compiler_files.extend([
                "//:nvvm_all_files",
            ])
    else:  # cuda toolkit not found
        cuda_path_for_subst = "cuda-not-found"
        compiler_files.append("//:compiler_deps")
    compiler_files_line = "compiler_files = " + repr(compiler_files) + ","
    device_runtime_static_libs_line = "device_runtime_static_libs = " + repr(cuda.device_runtime_static_libs_labels) + ","

    substitutions = {
        "# %{compiler_attribute_line}": compiler_attr_line,
        "# %{compiler_files_line}": compiler_files_line,
        "# %{device_runtime_static_libs_line}": device_runtime_static_libs_line,
        "%{clang_path}": clang_path_for_subst,  # Will be empty if label is used
        "%{clang_label}": clang_label_for_subst,  # Will be empty if path is used
        "%{cuda_path}": cuda_path_for_subst,
        "# %{cuda_h_line}": cuda_h_line,
        "%{cuda_version}": "{}.{}".format(cuda.version_major, cuda.version_minor),
        "%{nvcc_label}": cuda.nvcc_label,
        "%{nvlink_label}": cuda.nvlink_label,
        "%{link_stub_label}": cuda.link_stub_label,
        "%{bin2c_label}": cuda.bin2c_label,
        "%{fatbinary_label}": cuda.fatbinary_label,
        "%{ptxas_label}": cuda.ptxas_label,
    }
    if cuda.cicc_label:
        substitutions["# %{cicc_line}"] = "cicc = " + repr(cuda.cicc_label)
    if cuda.libdevice_label:
        substitutions["# %{libdevice_line}"] = "libdevice = " + repr(cuda.libdevice_label)

    if clang_label_for_subst:
        substitutions.pop("%{clang_path}")
    if clang_path_for_subst:
        substitutions.pop("%{clang_label}")

    repository_ctx.template(
        "toolchain/clang/BUILD",
        tpl_label,
        substitutions = substitutions,
        executable = False,
    )

def _toolchain_declaration(name, implementation, compiler_setting, version_setting, exec_constraints = []):
    lines = [
        "toolchain(",
        '    name = "{}",'.format(name),
    ]
    if exec_constraints:
        lines.extend([
            "    exec_compatible_with = {},".format(repr(exec_constraints)),
            "    target_compatible_with = {},".format(repr(exec_constraints)),
        ])
    lines.extend([
        "    target_settings = [",
        '        "@rules_cuda//cuda:is_enabled",',
        '        "{}",'.format(compiler_setting),
        '        ":{}",'.format(version_setting),
        "    ],",
        '    toolchain = "{}",'.format(implementation),
        '    toolchain_type = "@rules_cuda//cuda:toolchain_type",',
        '    visibility = ["//visibility:public"],',
        ")",
    ])
    return "\n".join(lines)

def _generate_toolchain_facade(repository_ctx):
    versions = sorted(repository_ctx.attr.toolchain_repositories.keys())
    default_version = repository_ctx.attr.version
    host_os = "linux" if _is_linux(repository_ctx) else "windows"

    nvcc = []
    clang = []
    for version in versions:
        label = _version_label(version)
        setting = "toolkit_version_is_{}".format(label)
        definition = [
            "config_setting(",
            '    name = "{}",'.format(setting),
            '    flag_values = {{"@rules_cuda//cuda:version": "{}"}},'.format(version),
            ")",
        ]
        nvcc.extend(definition)
        clang.extend(definition)
        repo = repository_ctx.attr.toolchain_repositories[version]
        nvcc.extend(_nvcc_toolchain_declarations(repo, setting, host_os, label))
        clang.append(_toolchain_declaration(
            "clang-{}-toolchain".format(label),
            repo + "//toolchain/clang:clang-local",
            "@rules_cuda//cuda:compiler_is_clang",
            setting,
        ))

    default_setting = [
        "config_setting(",
        '    name = "toolkit_version_is_default",',
        '    flag_values = {"@rules_cuda//cuda:version": ""},',
        ")",
    ]
    nvcc.extend(default_setting)
    clang.extend(default_setting)
    default_repo = repository_ctx.attr.toolchain_repositories[default_version]
    nvcc.extend(_nvcc_toolchain_declarations(default_repo, "toolkit_version_is_default", host_os))
    clang.append(_toolchain_declaration(
        "clang-local-toolchain",
        default_repo + "//toolchain/clang:clang-local",
        "@rules_cuda//cuda:compiler_is_clang",
        "toolkit_version_is_default",
    ))

    repository_ctx.file("toolchain/BUILD", "\n\n".join(nvcc) + "\n")
    repository_ctx.file("toolchain/clang/BUILD", "\n\n".join(clang) + "\n")

def _nvcc_toolchain_declarations(repo, setting, host_os, version_label = ""):
    suffix = "-" + version_label if version_label else ""
    declarations = []
    for os in ["linux", "windows"]:
        constraints = ["@platforms//os:" + os]
        declarations.append(_toolchain_declaration(
            "nvcc-{}{}-toolchain".format(os, suffix),
            repo + "//toolchain:nvcc-" + os,
            "@rules_cuda//cuda:compiler_is_nvcc",
            setting,
            constraints,
        ))
    declarations.append(
        'alias(name = "nvcc-{}-toolchain", actual = ":nvcc-{}{}-toolchain", visibility = ["//visibility:public"])'.format(
            version_label or "local",
            host_os,
            suffix,
        ),
    )
    return declarations

template_helper = struct(
    dummy_target_for = _dummy_target_for,
    generate_build = _generate_build,
    generate_defs_bzl = _generate_defs_bzl,
    generate_disabled_build = _generate_disabled_build,
    generate_facade_build = _generate_facade_build,
    generate_redist_bzl = _generate_redist_bzl,
    generate_toolchain_build = _generate_toolchain_build,
    generate_toolchain_clang_build = _generate_toolchain_clang_build,
    generate_toolchain_facade = _generate_toolchain_facade,
)
