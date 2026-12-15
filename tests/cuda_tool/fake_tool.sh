#!/usr/bin/env bash
set -euo pipefail

test "$(helper.sh)" = "helper found"
if [[ "${EXPECT_LOADER_FILTERING:-0}" = 1 ]]; then
  test -z "${LD_LIBRARY_PATH+x}"
  test -z "${PYTHONPATH+x}"
fi

# Model the tool's dependency on files adjacent to its executable.
test "$(cat "$(dirname "$0")/support.txt")" = "tool support file"
printf '%s\0' "$@" > "$TEST_TMPDIR/tool_args"
exit "${FAKE_TOOL_EXIT_CODE:-0}"
