#!/usr/bin/env bash
set -euo pipefail

test "$(helper.sh)" = "helper found"

# Model the tool's dependency on files adjacent to its executable.
test "$(cat "$(dirname "$0")/support.txt")" = "tool support file"
printf '%s\0' "$@" > "$TEST_TMPDIR/tool_args"
exit "${FAKE_TOOL_EXIT_CODE:-0}"
