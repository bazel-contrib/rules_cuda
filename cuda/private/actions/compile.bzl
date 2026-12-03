load("@bazel_skylib//lib:paths.bzl", "paths")
load("@bazel_tools//tools/build_defs/cc:action_names.bzl", CC_ACTION_NAMES = "ACTION_NAMES")
load("@rules_cc//cc/common:cc_common.bzl", "cc_common")
load("//cuda/private:action_names.bzl", "ACTION_NAMES")
load("//cuda/private:cuda_helper.bzl", "cuda_helper")
load("//cuda/private:rules/common.bzl", "ALLOW_CUDA_SRCS")

def _has_gcov_note_flag(raw_flag):
    for token in raw_flag.split(","):
        if token in ("--coverage", "-ftest-coverage"):
            return True
    return False

def _emits_gcov_gcno(cmd, is_nvcc):
    """Returns True if the compile command line causes the compiler to write a .gcno file."""
    if not is_nvcc:
        return any([f in ("--coverage", "-ftest-coverage") for f in cmd])
    next_is_host_flag = False
    for arg in cmd:
        if next_is_host_flag:
            next_is_host_flag = False
            if _has_gcov_note_flag(arg):
                return True
            continue
        if arg in ("-Xcompiler", "--compiler-options"):
            next_is_host_flag = True
        elif arg.startswith("-Xcompiler="):
            if _has_gcov_note_flag(arg[len("-Xcompiler="):]):
                return True
        elif arg.startswith("--compiler-options="):
            if _has_gcov_note_flag(arg[len("--compiler-options="):]):
                return True
    return False

def compile(
        ctx,
        cuda_toolchain,
        cc_toolchain,
        srcs,
        common,
        pic = False,
        rdc = False,
        gcno_files = None,
        _prefix = "_objs"):
    """Perform CUDA compilation, return compiled object files.

    Notes:

    - If `rdc` is set to `True`, then an additional step of device link must be performed.
    - The rules should call this action only once in case srcs have non-unique basenames,
      say `foo/kernel.cu` and `bar/kernel.cu`.

    Args:
        ctx: A [context object](https://bazel.build/rules/lib/ctx).
        cuda_toolchain: A `platform_common.ToolchainInfo` of a cuda toolchain, Can be obtained with `find_cuda_toolchain(ctx)`.
        cc_toolchain: A `CcToolchainInfo`. Can be obtained with `find_cpp_toolchain(ctx)`.
        srcs: A list of `File`s to be compiled.
        common: A cuda common object. Can be obtained with `cuda_helper.create_common(ctx)`
        pic: Whether the `srcs` are compiled for position independent code.
        rdc: Whether the `srcs` are compiled for relocatable device code.
        gcno_files: Optional list. When code coverage is enabled and the compile command emits
            gcov coverage notes (`--coverage` or `-ftest-coverage`), each compile declares its
            explicit `<object_stem>.gcno` output next to the object file and appends it here.
        _prefix: DON'T USE IT! Prefix of the output dir. Exposed for device link to redirect the output.

    Returns:
        A list of compiled object `File`s.
    """
    actions = ctx.actions
    cc_feature_configuration = cc_common.configure_features(
        ctx = ctx,
        cc_toolchain = cc_toolchain,
        requested_features = ctx.features,
        unsupported_features = ctx.disabled_features,
    )
    host_compiler = cc_common.get_tool_for_action(feature_configuration = cc_feature_configuration, action_name = CC_ACTION_NAMES.cpp_compile)
    cuda_compiler = cuda_toolchain.compiler_executable

    cuda_feature_config = cuda_helper.configure_features(ctx, cuda_toolchain, requested_features = [ACTION_NAMES.cuda_compile])
    artifact_category_name = cuda_helper.get_artifact_category_from_action(ACTION_NAMES.cuda_compile, pic, rdc)

    basename_counter = {}
    src_and_indexed_basenames = []
    for src in srcs:
        # this also filter out all header files
        basename = cuda_helper.get_basename_without_ext(src.basename, ALLOW_CUDA_SRCS, fail_if_not_match = False)
        if not basename:
            continue
        basename_index = basename_counter.setdefault(basename, default = 0)
        basename_counter[basename] += 1
        src_and_indexed_basenames.append((src, basename, basename_index))

    ret = []
    for src, basename, basename_index in src_and_indexed_basenames:
        filename = None
        filename = cuda_helper.get_artifact_name(cuda_toolchain, artifact_category_name, basename)

        # Objects are placed in <_prefix>/<tgt_name>/<filename>.
        # For files with the same basename, say srcs = ["kernel.cu", "foo/kernel.cu", "bar/kernel.cu"], we get
        # <_prefix>/<tgt_name>/0/kernel.<ext>, <_prefix>/<tgt_name>/1/kernel.<ext>, <_prefix>/<tgt_name>/2/kernel.<ext>.
        # Otherwise, the index is not presented.
        if basename_counter[basename] > 1:
            filename = "{}/{}".format(basename_index, filename)
        obj_file = actions.declare_file("{}/{}/{}".format(_prefix, ctx.attr.name, filename))
        ret.append(obj_file)

        var = cuda_helper.create_compile_variables(
            cuda_toolchain,
            cuda_feature_config,
            common.cuda_archs_info,
            common.sysroot,
            source_file = src.path,
            output_file = obj_file.path,
            host_compiler = host_compiler,
            compile_flags = common.compile_flags,
            host_compile_flags = common.host_compile_flags,
            toolchain_host_compile_flags = common.toolchain_host_compile_flags,
            include_paths = common.includes,
            quote_include_paths = common.quote_includes,
            system_include_paths = common.system_includes,
            external_include_paths = common.external_includes,
            defines = common.local_defines + common.defines,
            host_defines = common.host_local_defines + common.host_defines,
            ptxas_flags = common.ptxas_flags,
            cpp_copts = common.cpp_copts,
            cpp_cxxopts = common.cpp_cxxopts,
            cpp_linkopts = common.cpp_linkopts,
            use_pic = pic,
            use_rdc = rdc,
        )
        cmd = cuda_helper.get_command_line(cuda_feature_config, ACTION_NAMES.cuda_compile, var)
        env = cuda_helper.get_environment_variables(cuda_feature_config, ACTION_NAMES.cuda_compile, var)

        args = actions.args()
        args.add_all(cmd)

        outputs = [obj_file]
        code_coverage_enabled = getattr(common, "code_coverage_enabled", False)
        if code_coverage_enabled and not obj_file.basename.endswith(".obj") and "PWD" not in env:
            # Match Bazel's CppCompileAction: set PWD=/proc/self/cwd on Unix so gcc/clang
            # (including as nvcc's host compiler) embed /proc/self/cwd/... in .gcda paths
            # (expected by collect_coverage.sh's GCOV_PREFIX_STRIP=3) and in __llvm_covmap
            # source paths (stripped by collect_cc_coverage.sh's sed 's#/proc/self/cwd/##').
            env = dict(env, PWD = "/proc/self/cwd")
        if (gcno_files != None and
            code_coverage_enabled and
            _emits_gcov_gcno(cmd, cuda_toolchain.toolchain_identifier == "nvcc")):
            # Both GCC and Clang (whether invoked directly or as nvcc's host compiler via -o <obj_file>)
            # write the gcov notes file next to the output object file with its extension replaced by .gcno.
            gcno_file = actions.declare_file(
                paths.replace_extension(obj_file.basename, ".gcno"),
                sibling = obj_file,
            )
            outputs.append(gcno_file)
            gcno_files.append(gcno_file)

        actions.run(
            executable = cuda_compiler,
            arguments = [args],
            outputs = outputs,
            inputs = depset([src], transitive = [common.headers, cc_toolchain.all_files, cuda_toolchain.all_files]),
            env = env,
            mnemonic = "CudaCompile",
            progress_message = "Compiling %s" % src.path,
        )
    return ret
