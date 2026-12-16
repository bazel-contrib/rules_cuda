#!/usr/bin/env bash
set -euo pipefail

source "$TEST_SRCDIR/bazel_tools/tools/bash/runfiles/runfiles.bash"
launcher="$(rlocation '%{launcher}')"
plain="$(rlocation '%{launcher_without_defaults}')"
# Put a shim first on PATH: this test never runs the machine's sudo.
sudo_launcher="$(rlocation '%{sudo_launcher}')"
mkdir -p "$TEST_TMPDIR/sudo-bin"
cp "$(rlocation '%{fake_sudo}')" "$TEST_TMPDIR/sudo-bin/sudo"
chmod +x "$TEST_TMPDIR/sudo-bin/sudo"
export PATH="$TEST_TMPDIR/sudo-bin:$PATH"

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

# The explicit sudo target uses the declared tool's runfiles and preserves argv.
sudo_defaults=(--target-processes all)
sudo_expected=("${sudo_defaults[@]}" "${args[@]}")
"$sudo_launcher" "${args[@]}"
check_args sudo_expected
EXPECT_LOADER_FILTERING=1 LD_LIBRARY_PATH='/filtered loader path' PYTHONPATH='/filtered python path' \
  "$sudo_launcher" "${args[@]}"
check_args sudo_expected

# The ordinary launcher never invokes sudo, including when the tool fails.
rm "$TEST_TMPDIR/sudo_args"
FAKE_SUDO_EXIT_CODE=77 "$plain" "${args[@]}"
check_args args
test ! -e "$TEST_TMPDIR/sudo_args"
status=0
FAKE_SUDO_EXIT_CODE=77 FAKE_TOOL_EXIT_CODE=42 "$plain" "${args[@]}" || status=$?
test "$status" = 42
test ! -e "$TEST_TMPDIR/sudo_args"

# Interactive binary runs may prompt, but test actions must never prompt.
EXPECT_NONINTERACTIVE=0 RUNFILES_DIR="$TEST_SRCDIR" TEST_SRCDIR='' "$sudo_launcher" "${args[@]}"
check_args sudo_expected

# A run-under launcher must not pass its own runfiles environment to the app.
cp "$sudo_launcher" "$TEST_TMPDIR/run-under"
ln -s "$TEST_SRCDIR" "$TEST_TMPDIR/run-under.runfiles"
EXPECT_NONINTERACTIVE=0 EXPECT_NO_RUNFILES_ENV=1 TEST_SRCDIR='' \
  env -u RUNFILES_DIR -u RUNFILES_MANIFEST_FILE -u RUNFILES_MANIFEST_ONLY \
  "$TEST_TMPDIR/run-under" "${args[@]}"
check_args sudo_expected

# Preserve caller-provided test trees and explicitly empty manifest-only values.
EXPECT_RUNFILES_DIR="$TEST_SRCDIR" EXPECT_RUNFILES_MANIFEST_FILE=unset EXPECT_RUNFILES_MANIFEST_ONLY=unset \
  RUNFILES_DIR="$TEST_SRCDIR" env -u RUNFILES_MANIFEST_FILE -u RUNFILES_MANIFEST_ONLY \
  "$sudo_launcher" "${args[@]}"
check_args sudo_expected
EXPECT_RUNFILES_DIR='' EXPECT_RUNFILES_MANIFEST_FILE="$manifest" EXPECT_RUNFILES_MANIFEST_ONLY=1 \
  RUNFILES_DIR='' RUNFILES_MANIFEST_FILE="$manifest" RUNFILES_MANIFEST_ONLY=1 \
  "$sudo_launcher" "${args[@]}"
check_args sudo_expected

# The unprivileged branch must restore the same incoming environment.
cp "$plain" "$TEST_TMPDIR/run-under-plain"
ln -s "$TEST_SRCDIR" "$TEST_TMPDIR/run-under-plain.runfiles"
EXPECT_NO_RUNFILES_ENV=1 TEST_SRCDIR='' \
  env -u RUNFILES_DIR -u RUNFILES_MANIFEST_FILE -u RUNFILES_MANIFEST_ONLY \
  "$TEST_TMPDIR/run-under-plain" "${args[@]}"
check_args args

# Both authentication errors and tool/application failures must remain failures.
status=0
FAKE_SUDO_EXIT_CODE=77 "$sudo_launcher" "${args[@]}" || status=$?
test "$status" = 77
for code in 1 42; do
  status=0
  FAKE_TOOL_EXIT_CODE="$code" "$sudo_launcher" "${args[@]}" || status=$?
  test "$status" = "$code"
done

# Run-under execution and manifest-only lookup must not need adjacent runfiles.
cp "$sudo_launcher" "$TEST_TMPDIR/sudo-launcher"
RUNFILES_DIR="$TEST_SRCDIR" "$TEST_TMPDIR/sudo-launcher" "${args[@]}"
check_args sudo_expected
RUNFILES_DIR='' RUNFILES_MANIFEST_FILE="$manifest" RUNFILES_MANIFEST_ONLY=1 \
  "$TEST_TMPDIR/sudo-launcher" "${args[@]}"
check_args sudo_expected
