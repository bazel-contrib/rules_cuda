#!/bin/bash

this_dir=$(realpath $(dirname $0))

# Parse arguments
skip_root=false
skip_none=false
skip_rules=false
skip_components_workspace=false
skip_components_bzlmod=false
skip_redist_json=false
skip_redist_json_multi=false
skip_redist_json_collision=false
skip_redist_json_version_gate=false
skip_versioned_headers=false
skip_redist_json_cross_major=false
skip_redist_json_rdc_culibos=false
skip_windows_arm64=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --no-root)
            skip_root=true; shift ;;
        --no-none)
            skip_none=true; shift ;;
        --no-rules)
            skip_rules=true; shift ;;
        --no-components-workspace)
            skip_components_workspace=true; shift ;;
        --no-components-bzlmod)
            skip_components_bzlmod=true; shift ;;
        --no-components)
            skip_components_workspace=true; skip_components_bzlmod=true; shift ;;
        --no-redist)
            skip_redist_json=true; shift ;;
        --no-redist-multi)
            skip_redist_json_multi=true; shift ;;
        --no-redist-collision)
            skip_redist_json_collision=true; shift ;;
        --no-redist-version-gate)
            skip_redist_json_version_gate=true; shift ;;
        --no-versioned-headers)
            skip_versioned_headers=true; shift ;;
        --no-redist-cross-major)
            skip_redist_json_cross_major=true; shift ;;
        --no-redist-rdc-culibos)
            skip_redist_json_rdc_culibos=true; shift ;;
        --no-windows-arm64)
            skip_windows_arm64=true; shift ;;
        *)
            echo "Unknown option: $1" >&2; shift ;;
    esac
done

set -ex

if [ "$skip_windows_arm64" = false ]; then
    bash "$this_dir/toolchain_windows_arm64/test.sh"
fi

redist_platform_args=()
if [[ "$RUNNER_OS" == "Windows" ]] || [[ "$(uname -s 2>/dev/null)" =~ MINGW|MSYS|CYGWIN ]]; then
    # Target redist is auto-detected from the Windows host platform's
    # @platforms//os:windows + @platforms//cpu:x86_64 constraints. exec_platform
    # is set defensively to guarantee the windows-x86_64 nvcc redist regardless
    # of how the exec configuration's platform is declared.
    redist_platform_args=(
        --@rules_cuda//cuda:exec_platform=windows-x86_64
    )
fi

# Check toolchain declarations and compiler selection across CUDA releases.
if [ "$skip_redist_json_cross_major" = false ]; then
cat <<- EOF

============================================================
=== TEST: TOOLCHAIN WITH REDISTRIB.JSON (BZLMOD CROSS-MAJOR)
============================================================
EOF
pushd "$this_dir/toolchain_redist_json_cross_major"
    # Both execution OSes must remain available, independently of the client OS.
    for exec_os in linux windows; do
        for version in 12_8_1 13_0_1; do
            versioned_toolchain=$(env -u CUDA_REDIST_VERSION_OVERRIDE bazel query \
                "@cuda//toolchain:nvcc-${exec_os}-${version}-toolchain" --enable_bzlmod --output=build)
            if ! [[ $versioned_toolchain == *"cuda_toolchain_${version}//toolchain:nvcc-${exec_os}"* ]]; then exit 1; fi
        done
        default_toolchain=$(env -u CUDA_REDIST_VERSION_OVERRIDE bazel query \
            "@cuda//toolchain:nvcc-${exec_os}-toolchain" --enable_bzlmod --output=build)
        if ! [[ $default_toolchain == *"cuda_toolchain_13_0_1//toolchain:nvcc-${exec_os}"* ]]; then exit 1; fi
    done
    host_os=linux
    if [[ ${#redist_platform_args[@]} -gt 0 ]]; then host_os=windows; fi
    for version in local 12_8_1 13_0_1; do
        suffix="-${version}"
        if [[ $version == local ]]; then suffix=; fi
        host_toolchain=$(env -u CUDA_REDIST_VERSION_OVERRIDE bazel query \
            "@cuda//toolchain:nvcc-${version}-toolchain" --enable_bzlmod --output=build)
        if ! [[ $host_toolchain == *"//toolchain:nvcc-${host_os}${suffix}-toolchain"* ]]; then exit 1; fi
    done

    cross_major_args=(--enable_bzlmod --@rules_cuda//cuda:archs=sm_80 "${redist_platform_args[@]}")
    env -u CUDA_REDIST_VERSION_OVERRIDE bazel build //:kernel_lib \
        --@rules_cuda//cuda:compiler=nvcc --@rules_cuda//cuda:version=12.8.1 "${cross_major_args[@]}"
    env -u CUDA_REDIST_VERSION_OVERRIDE bazel build //:kernel_lib \
        --@rules_cuda//cuda:compiler=nvcc --@rules_cuda//cuda:version=13.0.1 "${cross_major_args[@]}"
    env -u CUDA_REDIST_VERSION_OVERRIDE bazel build //:kernel_lib \
        --@rules_cuda//cuda:compiler=nvcc --@rules_cuda//cuda:version= "${cross_major_args[@]}"
    env -u CUDA_REDIST_VERSION_OVERRIDE bazel build //:kernel_lib --nobuild \
        --@rules_cuda//cuda:compiler=clang --@rules_cuda//cuda:version=12.8.1 "${cross_major_args[@]}"
    env -u CUDA_REDIST_VERSION_OVERRIDE bazel build //:kernel_lib --nobuild \
        --@rules_cuda//cuda:compiler=clang --@rules_cuda//cuda:version=13.0.1 "${cross_major_args[@]}"
    # CUDA 13 moved cicc and libdevice from nvcc to nvvm; @cuda must follow the selected release.
    for target in cicc libdevice libdevice.10.bc; do
        files=$(env -u CUDA_REDIST_VERSION_OVERRIDE bazel cquery "@cuda//:${target}" --output=files \
            --@rules_cuda//cuda:version=12.8.1 "${cross_major_args[@]}")
        if ! [[ $files == *"cuda_nvcc_"* ]]; then exit 1; fi
        files=$(env -u CUDA_REDIST_VERSION_OVERRIDE bazel cquery "@cuda//:${target}" --output=files \
            --@rules_cuda//cuda:version=13.0.1 "${cross_major_args[@]}")
        if ! [[ $files == *"cuda_nvvm_"* ]]; then exit 1; fi
    done
    # Targets only available in CUDA 13 (e.g. crt_headers) fall back to dummy on CUDA 12.
    crt_12=$(env -u CUDA_REDIST_VERSION_OVERRIDE bazel cquery 'deps(@cuda//:crt_headers, 1)' \
        --@rules_cuda//cuda:version=12.8.1 "${cross_major_args[@]}")
    if ! [[ $crt_12 == *"//cuda/dummy:dummy"* ]]; then exit 1; fi
    crt_13=$(env -u CUDA_REDIST_VERSION_OVERRIDE bazel cquery 'deps(@cuda//:crt_headers, 3)' \
        --@rules_cuda//cuda:version=13.0.1 "${cross_major_args[@]}")
    if ! grep -Eq 'cuda_crt_(linux|windows)_[^/]+_13_0_1//' <<< "$crt_13"; then exit 1; fi
    # Standalone @cuda_<comp> facades also route by selected version and platform.
    for ver_tok in 12.8.1:12_8_1 13.0.1:13_0_1; do
        IFS=: read -r ver tok <<< "$ver_tok"
        curand_deps=$(env -u CUDA_REDIST_VERSION_OVERRIDE bazel cquery 'deps(@cuda_curand//:curand, 2)' \
            --@rules_cuda//cuda:version="$ver" "${cross_major_args[@]}")
        if ! grep -Eq "cuda_curand_(linux|windows)_[^/]+_${tok}//" <<< "$curand_deps"; then exit 1; fi
    done
    crt_comp_12=$(env -u CUDA_REDIST_VERSION_OVERRIDE bazel cquery 'deps(@cuda_crt//:crt_headers, 1)' \
        --@rules_cuda//cuda:version=12.8.1 "${cross_major_args[@]}")
    if ! [[ $crt_comp_12 == *"//cuda/dummy:dummy"* ]]; then exit 1; fi
    crt_comp_13=$(env -u CUDA_REDIST_VERSION_OVERRIDE bazel cquery 'deps(@cuda_crt//:crt_headers, 2)' \
        --@rules_cuda//cuda:version=13.0.1 "${cross_major_args[@]}")
    if ! grep -Eq 'cuda_crt_(linux|windows)_[^/]+_13_0_1//' <<< "$crt_comp_13"; then exit 1; fi
    # Windows binaries need the cudart DLL of CUDA 12. Since CUDA 13 the driver has the runtime.
    cudart_dlls=$(env -u CUDA_REDIST_VERSION_OVERRIDE bazel query \
        'labels(shared_library, deps(@cuda//:cuda_runtime))' --enable_bzlmod)
    if ! [[ $cudart_dlls == *_12_8_1//:cudart/bin/cudart64_12.dll* ]]; then exit 1; fi
    if [[ $cudart_dlls == *cudart64_13.dll* ]]; then exit 1; fi
    bazel clean && bazel shutdown
popd
fi

# CUDA 13 moved libculibos.a from cudart to culibos. Both @cuda//:culibos_a and RDC
# device links must take it from the selected release. The culibos archive is Linux-only.
if [ "$skip_redist_json_rdc_culibos" = false ] && [[ ${#redist_platform_args[@]} -eq 0 ]]; then
cat <<- EOF

============================================================
=== TEST: RDC CULIBOS WITH REDISTRIB.JSON (BZLMOD CROSS-MAJOR)
============================================================
EOF
pushd "$this_dir/toolchain_redist_json_rdc_culibos"
    for spec in 12.8.1:cuda_cudart_:13_0_1 13.0.1:cuda_culibos_:12_8_1; do
        IFS=: read -r version culibos_owner wrong_ver <<< "$spec"
        culibos_deps=$(env -u CUDA_REDIST_VERSION_OVERRIDE bazel cquery 'deps(@cuda//:culibos_a, 3)' \
            --enable_bzlmod --@rules_cuda//cuda:version="$version")
        if ! grep -q "${culibos_owner}" <<< "$culibos_deps"; then exit 1; fi
        if grep -q "_${wrong_ver}//" <<< "$culibos_deps"; then exit 1; fi
        dlink_inputs=$(env -u CUDA_REDIST_VERSION_OVERRIDE bazel aquery 'mnemonic("CudaDeviceLink|nvlink", //:kernel_lib)' \
            --enable_bzlmod --@rules_cuda//cuda:version="$version" --output=text | grep 'Inputs: ')
        if ! grep -q "${culibos_owner}[^ ,]*/libculibos\.a" <<< "$dlink_inputs"; then exit 1; fi
        if grep -q "_${wrong_ver}/" <<< "$dlink_inputs"; then exit 1; fi
    done
    bazel clean && bazel shutdown
popd
fi

# toolchain configured by the root module of the user
if [ "$skip_root" = false ]; then
cat <<- EOF

============================================================
=== TEST: TOOLCHAIN CONFIGURED BY ROOT MODULE
============================================================
EOF
pushd "$this_dir/toolchain_root"
    bazel build //... --@rules_cuda//cuda:enable=False
    bazel build //... --@rules_cuda//cuda:enable=True
    bazel build //:optionally_use_rule --@rules_cuda//cuda:enable=False
    bazel build //:optionally_use_rule --@rules_cuda//cuda:enable=True
    bazel build //:use_library
    bazel build //:use_rule
    bazel clean && bazel shutdown
popd
fi

# conflicting redistrib.json definitions should fail during module extension evaluation
if [ "$skip_redist_json_collision" = false ]; then
cat <<- EOF

============================================================
=== TEST: TOOLCHAIN WITH REDISTRIB.JSON CONFLICT (BZLMOD)
============================================================
EOF
pushd "$this_dir/toolchain_redist_json_collision"
    ERR=$(CUDA_REDIST_VERSION_OVERRIDE= bazel build --enable_bzlmod //:probe 2>&1 || true)
    if ! [[ $ERR == *"Conflicting CUDA component definition for cudart on linux-x86_64 at version"* ]]; then exit 1; fi
    bazel clean && bazel shutdown
popd
fi

# toolchain does not exists
if [ "$skip_none" = false ]; then
cat <<- EOF

============================================================
=== TEST: TOOLCHAIN DOES NOT EXIST
============================================================
EOF
pushd "$this_dir/toolchain_none"
    # analysis pass
    bazel build //... --@rules_cuda//cuda:enable=False
    bazel build //... --@rules_cuda//cuda:enable=True

    # force build optional targets
    bazel build //:optionally_use_rule --@rules_cuda//cuda:enable=False
    ERR=$(bazel build //:optionally_use_rule --@rules_cuda//cuda:enable=True 2>&1 || true)
    if ! [[ $ERR == *"didn't satisfy constraint"*"valid_toolchain_is_configured"* ]]; then exit 1; fi

    # use library should analyse build successfully (empty cuda_runtime target exists)
    bazel build //:use_library

    # every @cuda target loads, so query works through select() branches that name them
    bazel query 'deps(//:optionally_use_library)'
    bazel build //:optionally_use_library --@rules_cuda//cuda:enable=False
    ERR=$(bazel build //:optionally_use_library --@rules_cuda//cuda:enable=True 2>&1 || true)
    if ! [[ $ERR =~ "is incompatible" ]]; then exit 1; fi

    # use rule analyses correctly but fails during compilation because cuda toolkit doesn't exist
    ERR=$(bazel build //:use_rule 2>&1 || true)
    # nvcc toolchain fails with "nvcc of cuda toolkit does not exist", clang toolchain fails with "cannot find CUDA installation"
    if ! [[ $ERR =~ "nvcc of cuda toolkit does not exist" || $ERR =~ "cannot find CUDA installation" ]]; then exit 1; fi
    if ! [[ $ERR =~ "ERROR: Build did NOT complete successfully" ]]; then exit 1; fi

    bazel clean && bazel shutdown
popd
fi

# toolchain configured by rules_cuda
if [ "$skip_rules" = false ]; then
cat <<- EOF

============================================================
=== TEST: TOOLCHAIN CONFIGURED BY RULES_CUDA
============================================================
EOF
pushd "$this_dir/toolchain_rules"
    bazel build //... --@rules_cuda//cuda:enable=False
    bazel build //... --@rules_cuda//cuda:enable=True
    bazel build //:optionally_use_rule --@rules_cuda//cuda:enable=False
    bazel build //:optionally_use_rule --@rules_cuda//cuda:enable=True
    bazel build //:use_library
    bazel build //:use_rule
    bazel clean && bazel shutdown
popd
fi

# toolchain configured with deliverables (manual components with workspace)
if [ "$skip_components_workspace" = false ]; then
cat <<- EOF

============================================================
=== TEST: TOOLCHAIN WITH MANUAL COMPONENTS (WORKSPACE)
============================================================
EOF
pushd "$this_dir/toolchain_components"
    bazel build --enable_workspace //... --@rules_cuda//cuda:enable=False
    bazel build --enable_workspace //... --@rules_cuda//cuda:enable=True
    bazel build --enable_workspace //:optionally_use_rule --@rules_cuda//cuda:enable=False
    bazel build --enable_workspace //:optionally_use_rule --@rules_cuda//cuda:enable=True
    bazel build --enable_workspace //:use_library
    bazel build --enable_workspace //:use_rule
    bazel clean && bazel shutdown
popd
fi

# toolchain configured with deliverables (manual components with bzlmod)
if [ "$skip_components_bzlmod" = false ]; then
cat <<- EOF

============================================================
=== TEST: TOOLCHAIN WITH MANUAL COMPONENTS (BZLMOD)
============================================================
EOF
pushd "$this_dir/toolchain_components"
    bazel build --enable_bzlmod //... --@rules_cuda//cuda:enable=False
    bazel build --enable_bzlmod //... --@rules_cuda//cuda:enable=True
    bazel build --enable_bzlmod //:optionally_use_rule --@rules_cuda//cuda:enable=False
    bazel build --enable_bzlmod //:optionally_use_rule --@rules_cuda//cuda:enable=True
    bazel build --enable_bzlmod //:use_library
    bazel build --enable_bzlmod //:use_rule
    bazel clean && bazel shutdown
popd
fi

# toolchain configured with deliverables (redistrib.json with workspace)
if [ "$skip_redist_json" = false ]; then
cat <<- EOF

============================================================
=== TEST: TOOLCHAIN WITH REDISTRIB.JSON (WORKSPACE)
============================================================
EOF
pushd "$this_dir/toolchain_redist_json"
    bazel build --enable_workspace //... --@rules_cuda//cuda:enable=False "${redist_platform_args[@]}"
    bazel build --enable_workspace //... --@rules_cuda//cuda:enable=True "${redist_platform_args[@]}"
    bazel build --enable_workspace //:optionally_use_rule --@rules_cuda//cuda:enable=False "${redist_platform_args[@]}"
    bazel build --enable_workspace //:optionally_use_rule --@rules_cuda//cuda:enable=True "${redist_platform_args[@]}"
    bazel build --enable_workspace //:use_library "${redist_platform_args[@]}"
    bazel build --enable_workspace //:use_rule "${redist_platform_args[@]}"
    if [[ ${#redist_platform_args[@]} -eq 0 ]]; then
        # cuda_runtime_auto is Linux-only. Check the linkage mode of each binary
        # from its ELF dynamic section, not just that it builds.
        runtime_auto_args=(--enable_workspace --@rules_cuda//cuda:runtime=@cuda//:cuda_runtime_auto)
        bazel build "${runtime_auto_args[@]}" //:use_runtime_auto_dynamic //:use_runtime_auto_static

        dynamic_bin=$(bazel cquery "${runtime_auto_args[@]}" --output=files //:use_runtime_auto_dynamic 2>/dev/null)
        dynamic_needed=$(readelf -d "$dynamic_bin" | grep '(NEEDED)')
        if ! grep -Eq '\[libcudart\.so(\.[0-9]+)+\]' <<< "$dynamic_needed"; then
            echo "//:use_runtime_auto_dynamic must depend on a versioned libcudart.so, got:" >&2
            echo "$dynamic_needed" >&2
            exit 1
        fi

        static_bin=$(bazel cquery "${runtime_auto_args[@]}" --output=files //:use_runtime_auto_static 2>/dev/null)
        static_needed=$(readelf -d "$static_bin" | grep '(NEEDED)' || true)
        if grep -q 'libcudart' <<< "$static_needed"; then
            echo "//:use_runtime_auto_static must not depend on a shared libcudart, got:" >&2
            echo "$static_needed" >&2
            exit 1
        fi
    fi
    bazel clean && bazel shutdown
popd
fi

# toolchain configured with redistrib.json (multi-version with bzlmod)
if [ "$skip_redist_json_multi" = false ]; then
cat <<- EOF

============================================================
=== TEST: TOOLCHAIN WITH REDISTRIB.JSON (BZLMOD MULTI-VERSION)
============================================================
EOF
pushd "$this_dir/toolchain_redist_json_multi"
    env -u CUDA_REDIST_VERSION_OVERRIDE bazel build --enable_bzlmod //... --@rules_cuda//cuda:enable=False "${redist_platform_args[@]}"
    env -u CUDA_REDIST_VERSION_OVERRIDE bazel build --enable_bzlmod //... --@rules_cuda//cuda:enable=True "${redist_platform_args[@]}"
    env -u CUDA_REDIST_VERSION_OVERRIDE bazel build --enable_bzlmod //:optionally_use_rule --@rules_cuda//cuda:enable=False "${redist_platform_args[@]}"
    # Use analysis-only checks for older releases: CI's compiler may be unsupported
    # or emit PTX those toolkits cannot consume.
    env -u CUDA_REDIST_VERSION_OVERRIDE bazel build --nobuild --enable_bzlmod //:optionally_use_rule --@rules_cuda//cuda:enable=True --@rules_cuda//cuda:version=12.6.3 "${redist_platform_args[@]}"
    env -u CUDA_REDIST_VERSION_OVERRIDE bazel build --nobuild --enable_bzlmod //:optionally_use_rule --@rules_cuda//cuda:enable=True --@rules_cuda//cuda:version=11.7.0 "${redist_platform_args[@]}"
    env -u CUDA_REDIST_VERSION_OVERRIDE bazel build --enable_bzlmod //:use_library "${redist_platform_args[@]}"
    env -u CUDA_REDIST_VERSION_OVERRIDE bazel build --nobuild --enable_bzlmod //:use_rule --@rules_cuda//cuda:version=12.6.3 "${redist_platform_args[@]}"
    env -u CUDA_REDIST_VERSION_OVERRIDE bazel build --nobuild --enable_bzlmod //:use_rule --@rules_cuda//cuda:version=11.7.0 "${redist_platform_args[@]}"

    # Keep the override-only dedupe probe isolated so it cannot pollute later versioned builds.
    bazel clean && bazel shutdown
    CUDA_REDIST_VERSION_OVERRIDE=11.7.0 bazel build --enable_bzlmod //:optionally_use_rule --@rules_cuda//cuda:enable=False "${redist_platform_args[@]}"
    bazel clean && bazel shutdown
popd
fi

# Compiling against the LOWER of two declared versions, where the two straddle a
# version-gated nvcc flag. The toolchain used to report the maximum declared version
# regardless of which nvcc the component aliases resolved to, so a 12.x compile was
# handed a 12.9+-only flag and nvcc rejected it.
#
# Two things are pinned rather than inherited from the environment, because both would
# otherwise stop this testing what it is here to test:
#
#   - CUDA_REDIST_VERSION_OVERRIDE is unset. CI exports it for the whole script, and it
#     rewrites the version of EVERY redist_json, collapsing both declarations onto one
#     version.
#   - The compiler is pinned to nvcc. The flag under test is an nvcc flag, and clang
#     brings its own version coupling: it targets a PTX ISA its own release chose, which
#     the older toolkit's ptxas then rejects ("Unsupported .version 8.8").
if [ "$skip_redist_json_version_gate" = false ]; then
cat <<- EOF

============================================================
=== TEST: TOOLCHAIN WITH REDISTRIB.JSON (BZLMOD VERSION GATE)
============================================================
EOF
pushd "$this_dir/toolchain_redist_json_version_gate"
    version_gate_args=(--@rules_cuda//cuda:compiler=nvcc "${redist_platform_args[@]}")
    env -u CUDA_REDIST_VERSION_OVERRIDE bazel build --enable_bzlmod //:kernel_lib "${version_gate_args[@]}"
    env -u CUDA_REDIST_VERSION_OVERRIDE bazel build --enable_bzlmod //:kernel_lib --@rules_cuda//cuda:version=12.9.1 "${version_gate_args[@]}"
    env -u CUDA_REDIST_VERSION_OVERRIDE bazel build --enable_bzlmod //:kernel_lib --@rules_cuda//cuda:version=12.8.1 "${version_gate_args[@]}"
    ERR=$(env -u CUDA_REDIST_VERSION_OVERRIDE bazel build --enable_bzlmod //:kernel_lib \
        --@rules_cuda//cuda:version=12.7.1 "${version_gate_args[@]}" 2>&1 || true)
    if ! [[ $ERR == *"No matching toolchains found"* ]]; then exit 1; fi
    bazel clean && bazel shutdown
popd
fi

# Check header paths with two releases declared, then compile with the CI toolkit.
if [ "$skip_versioned_headers" = false ]; then
cat <<- EOF

============================================================
=== TEST: VERSIONED HEADERS (BZLMOD)
============================================================
EOF
pushd "$this_dir/toolchain_redist_json_cross_major"
    # CcInfo is native under Bazel 7 and Starlark-defined under Bazel 9 with the
    # rules_cc toolchain, so match its provider key and inspect both include fields.
    cccl_includes_expr='[v for k, v in providers(target).items() if k.endswith("CcInfo")][0].compilation_context.includes.to_list() + [v for k, v in providers(target).items() if k.endswith("CcInfo")][0].compilation_context.system_includes.to_list()'
    for header_target in thrust cccl_headers cuda_headers; do
        cccl_12=$(env -u CUDA_REDIST_VERSION_OVERRIDE bazel cquery \
            "@cuda//:${header_target}" --enable_bzlmod --output=starlark \
            "--starlark:expr=${cccl_includes_expr}" \
            --@rules_cuda//cuda:version=12.8.1 "${redist_platform_args[@]}")
        if ! [[ $cccl_12 == *'/cccl/include"'* ]]; then exit 1; fi
        if [[ $cccl_12 == *'/cccl/include/cccl"'* ]]; then exit 1; fi

        cccl_13=$(env -u CUDA_REDIST_VERSION_OVERRIDE bazel cquery \
            "@cuda//:${header_target}" --enable_bzlmod --output=starlark \
            "--starlark:expr=${cccl_includes_expr}" \
            --@rules_cuda//cuda:version=13.0.1 "${redist_platform_args[@]}")
        if ! [[ $cccl_13 == *'/cccl/include/cccl"'* ]]; then exit 1; fi
    done
    bazel clean && bazel shutdown
popd
pushd "$this_dir/toolchain_cccl_headers"
    bazel build --enable_bzlmod //:via_cccl_headers "${redist_platform_args[@]}"
    bazel build --enable_bzlmod //:via_cuda_headers "${redist_platform_args[@]}"
    bazel clean && bazel shutdown
popd
fi
