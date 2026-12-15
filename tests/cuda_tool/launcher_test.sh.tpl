#!/usr/bin/env bash
set -euo pipefail

source "$TEST_SRCDIR/bazel_tools/tools/bash/runfiles/runfiles.bash"
launcher="$(rlocation '%{launcher}')"
plain="$(rlocation '%{launcher_without_defaults}')"
args=(profile -- '/test path/program' 'argument with spaces' '' '$literal')
defaults=(--default 'value with spaces' "it's quoted" '$literal')
expected=("${defaults[@]}" "${args[@]}")

check_args() {
  local -n want=$1
  local actual=() arg
  while IFS= read -r -d '' arg; do
    actual+=("$arg")
  done < "$TEST_TMPDIR/tool_args"
  test "${#actual[@]}" = "${#want[@]}"
  for i in "${!want[@]}"; do
    test "${actual[$i]}" = "${want[$i]}"
  done
}

# Default arguments come first and every argument survives quoting unchanged.
"$launcher" "${args[@]}"
check_args expected

# A launcher without default arguments is transparent.
"$plain" "${args[@]}"
check_args args

# Preserve tool findings and application failures as nonzero test exits.
for code in 1 42; do
  status=0
  FAKE_TOOL_EXIT_CODE="$code" "$launcher" "${args[@]}" || status=$?
  test "$status" = "$code"
done

# A run_under launcher must also work without its own adjacent runfiles tree.
cp "$launcher" "$TEST_TMPDIR/launcher"
RUNFILES_DIR="$TEST_SRCDIR" "$TEST_TMPDIR/launcher" "${args[@]}"
check_args expected

# Exercise manifest-only lookup independently of the launcher's runfiles tree.
manifest="$TEST_TMPDIR/MANIFEST"
printf '%s %s\n' \
  bazel_tools/tools/bash/runfiles/runfiles.bash \
  "$TEST_SRCDIR/bazel_tools/tools/bash/runfiles/runfiles.bash" \
  "$TEST_WORKSPACE/tests/cuda_tool/fake_tool.sh" \
  "$TEST_SRCDIR/$TEST_WORKSPACE/tests/cuda_tool/fake_tool.sh" \
  "$TEST_WORKSPACE/tests/cuda_tool/helper.sh" \
  "$TEST_SRCDIR/$TEST_WORKSPACE/tests/cuda_tool/helper.sh" > "$manifest"
RUNFILES_DIR='' RUNFILES_MANIFEST_FILE="$manifest" RUNFILES_MANIFEST_ONLY=1 \
  "$TEST_TMPDIR/launcher" "${args[@]}"
check_args expected
