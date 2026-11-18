#!/usr/bin/env bash
# spc-1081 orchestrator baseline-full-suite job at base 5b06e97
set -u
cd /data/worktrees/spctr/spc-1081 || exit 2
export TMPDIR=/var/tmp/spc1081r2
mkdir -p "$TMPDIR"
J=/data/worktrees/spctr/spc-1081/jobs/baseline-run2
mkdir -p "$J" "$TMPDIR"
echo $$ > "$J/pid"
./scripts/run_tests.sh > "$J/out" 2>&1
echo "run_tests rc=$?" > "$J/done"
