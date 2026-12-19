#!/usr/bin/env bash
set -euo pipefail

test "$(helper.sh)" = "helper found"
if [[ "${EXPECT_NO_RUNFILES_ENV:-0}" = 1 ]]; then
  for name in RUNFILES_DIR RUNFILES_MANIFEST_FILE RUNFILES_MANIFEST_ONLY; do
    if [[ -v "$name" ]]; then
      echo "Unexpected runfiles variable: $name" >&2
      exit 1
    fi
  done
fi
if [[ -v EXPECT_RUNFILES_DIR ]]; then
  test "${RUNFILES_DIR-unset}" = "$EXPECT_RUNFILES_DIR"
  test "${RUNFILES_MANIFEST_FILE-unset}" = "$EXPECT_RUNFILES_MANIFEST_FILE"
  test "${RUNFILES_MANIFEST_ONLY-unset}" = "$EXPECT_RUNFILES_MANIFEST_ONLY"
fi
if [[ "${EXPECT_LOADER_FILTERING:-0}" = 1 ]]; then
  test -z "${LD_LIBRARY_PATH+x}"
  test -z "${PYTHONPATH+x}"
fi

# Model the tool's dependency on files adjacent to its executable.
test "$(cat "$(dirname "$0")/support.txt")" = "tool support file"
printf '%s\0' "$@" > "$TEST_TMPDIR/tool_args"
exit "${FAKE_TOOL_EXIT_CODE:-0}"
