#!/bin/bash
# Runs `bazel coverage` on a cc_test that links a cuda_library and checks that the
# combined lcov report has line coverage for the host code of the .cu source.
# Needs nvcc with a gcc host compiler and gcov; no GPU. Arguments are passed to bazel.

set -euo pipefail

cd "$(dirname "$0")"

bazel coverage "$@" --combined_report=lcov --instrumentation_filter='//tests/coverage[/:]' :host_coverage_test
report="$(bazel info "$@" output_path)/_coverage/_coverage_report.dat"

# Prints the execution count lcov reports for the source line that contains $1.
count() {
    local line
    line=$(grep -n -F -- "$1" host.cu | cut -d: -f1)
    awk -v line="$line" '
        /^SF:/ { in_cu = ($0 ~ /tests\/coverage\/host\.cu$/) }
        in_cu && $0 ~ "^DA:" line "," { split(substr($0, 4), f, ","); print f[2]; exit }
    ' "$report"
}

reached=$(count "// reached by host_coverage_test")
not_reached=$(count "// not reached by host_coverage_test")
if [[ -z "$reached" || "$reached" == 0 || "$not_reached" != 0 ]]; then
    echo "FAIL: expected host.cu line coverage in $report, got reached='$reached' not_reached='$not_reached'"
    cat "$report"
    exit 1
fi
echo "PASS: host.cu line coverage reached=$reached not_reached=$not_reached"
