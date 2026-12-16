#!/usr/bin/env bash
# No CUDA installation or profiler download is needed for this regression.
set -euo pipefail
rules_cuda="$(cd "$(dirname "$0")/../.." && pwd)"
work="$(mktemp -d)"
cleanup() {
  bazel --output_base="$work/output" shutdown >/dev/null 2>&1 || true
  rm -rf -- "$work"
}
trap cleanup EXIT
cp "$rules_cuda/.bazelversion" "$work/.bazelversion"

python3 - "$rules_cuda" "$work" <<'PY'
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

rules, work = map(Path, sys.argv[1:])
archive = work / 'nvcc.tar.gz'
with tarfile.open(archive, 'w:gz') as tar:
    for path in ['bin/nvcc', 'bin/nvlink', 'bin/ptxas', 'bin/bin2c', 'bin/fatbinary',
                 'bin/crt/link.stub', 'lib/libcudart.so']:
        data = b'#!/bin/sh\nexit 0\n'
        info = tarfile.TarInfo(path)
        info.size, info.mode = len(data), 0o755
        tar.addfile(info, io.BytesIO(data))

module = [
    'module(name = "cuda_tools_lazy_fetch_test")',
    'bazel_dep(name = "rules_cuda")',
    f'local_path_override(module_name = "rules_cuda", path = {json.dumps(str(rules))})',
    'cuda = use_extension("@rules_cuda//cuda:extensions.bzl", "toolchain")',
    'cuda.component(name = "fake_nvcc", component_name = "nvcc", version = "12.8.93", '
    f'url = {json.dumps(archive.as_uri())}, sha256 = "{hashlib.sha256(archive.read_bytes()).hexdigest()}")',
]
mapping = {'nvcc': '@fake_nvcc'}
for component in ['cccl', 'cudart']:
    name = 'fake_' + component
    module.append(f'cuda.component(name = "{name}", component_name = "{component}", '
                  f'version = "12.8.93", url = {json.dumps(archive.as_uri())}, '
                  f'sha256 = "{hashlib.sha256(archive.read_bytes()).hexdigest()}")')
    mapping[component] = '@' + name
for component in ['cuobjdump', 'nvdisasm', 'nsight_compute', 'nsight_systems']:
    name = 'unused_' + component
    missing = (work / ('should-not-fetch-' + component + '.tar.xz')).as_uri()
    if component == 'nsight_systems':
        nsys_index = len(module)
    if component == 'nsight_compute':
        ncu_index = len(module)
    module.append(f'cuda.component(name = "{name}", component_name = "{component}", '
                  f'version = "12.8.93", url = {json.dumps(missing)}, sha256 = "{"0" * 64}")')
    mapping[component] = '@' + name
module += [f'cuda.toolkit(name = "cuda", version = "12.8.0", components_mapping = {json.dumps(mapping)})',
           'use_repo(cuda, "cuda")']
(work / 'MODULE.bazel').write_text('\n'.join(module) + '\n')
(work / 'BUILD.bazel').touch()

# A tiny installed Nsight layout exercises extraction cleanup without its SDK.
archive = work / 'nsys.tar.gz'
with tarfile.open(archive, 'w:gz') as tar:
    # Model the vendor entrypoint that fails when bin/nsys is materialized as a
    # regular file by remote execution. The real architecture entrypoint works.
    for path, data in [('bin/nsys', b'#!/bin/sh\necho wrong-entrypoint >&2\nexit 97\n'),
                       ('target-linux-x64/nsys', b'#!/bin/sh\necho fake-nsys\n'),
                       ('.packages/installer.deb', b'installer copy')]:
        info = tarfile.TarInfo(path)
        info.size, info.mode = len(data), 0o755
        tar.addfile(info, io.BytesIO(data))
module[nsys_index] = ('cuda.component(name = "unused_nsight_systems", component_name = "nsight_systems", '
                     f'version = "12.8.93", url = {json.dumps(archive.as_uri())}, '
                     f'sha256 = "{hashlib.sha256(archive.read_bytes()).hexdigest()}")')
(work / 'MODULE.with-nsys').write_text('\n'.join(module) + '\n')

# Import is an offline mode: profiling-only defaults make real NCU reject it.
archive = work / 'ncu.tar.gz'
with tarfile.open(archive, 'w:gz') as tar:
    data = b'''#!/bin/sh
test "$#" = 5 && test "$1" = --import && test -f "$2" &&
test "$3" = --page && test "$4" = raw && test "$5" = --csv || exit 97
echo fake-ncu-import
'''
    info = tarfile.TarInfo('ncu')
    info.size, info.mode = len(data), 0o755
    tar.addfile(info, io.BytesIO(data))
module[ncu_index] = ('cuda.component(name = "unused_nsight_compute", component_name = "nsight_compute", '
                     f'version = "12.8.93", url = {json.dumps(archive.as_uri())}, '
                     f'sha256 = "{hashlib.sha256(archive.read_bytes()).hexdigest()}")')
(work / 'MODULE.with-ncu').write_text('\n'.join(module) + '\n')
PY

cd "$work"
# All four tools are configured, but a normal header dependency must not fetch them.
bazel --output_base="$work/output" build @cuda//:cuda_headers

# Prove the missing-archive control is live when a tool is actually selected.
if bazel --output_base="$work/output" build @cuda//:ncu_bin >tool.log 2>&1; then
  echo 'Expected the explicitly requested profiler to fetch its missing archive' >&2
  exit 1
fi
grep -q 'should-not-fetch-nsight_compute.tar.xz' tool.log

# Selecting Nsight fetches its fixture but discards the bundled installer copy.
mv MODULE.with-nsys MODULE.bazel
bazel --output_base="$work/output" build @cuda//:nsys_bin
binary="$(bazel --output_base="$work/output" cquery @cuda//:nsys_bin --output=files)"
exec_root="$(bazel --output_base="$work/output" info execution_root)"
test "$("$exec_root/$binary")" = fake-nsys
test ! -e "$exec_root/$(dirname "$binary")/../.packages"

# Exercise both public launchers, without CUDA, counters, or actual elevation.
mv MODULE.with-ncu MODULE.bazel
report="$work/report with spaces.ncu-rep"
touch "$report"
test "$(bazel --output_base="$work/output" run @rules_cuda//tools/ncu -- --import "$report" --page raw --csv)" = fake-ncu-import
mkdir "$work/sudo-bin"
cp "$rules_cuda/tests/cuda_tool/fake_sudo.sh" "$work/sudo-bin/sudo"
chmod +x "$work/sudo-bin/sudo"
bazel --output_base="$work/output" run --script_path="$work/import.sh" \
  @rules_cuda//tools/ncu:sudo -- --import "$report" --page raw --csv
test "$(PATH="$work/sudo-bin:$PATH" TEST_TMPDIR="$work" TEST_SRCDIR='' EXPECT_NONINTERACTIVE=0 \
  "$work/import.sh")" = fake-ncu-import
