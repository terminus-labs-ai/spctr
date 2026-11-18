#!/usr/bin/env bash
# Clean red-run driver for spc-1081. Markers exist only in files and in the
# argv of dedicated carrier processes; no orchestration command line carries
# one (a marker literal in this script would itself match the host-wide scan).
set -u
WT=/data/worktrees/spctr/spc-1081
A=/data/artifacts/spctr/spc-1081/run2/red
cd "$WT" || exit 2
D=packages/spctr/tests/test_discord_handler.py
G=packages/spctr/tests/test_tool_test_guard.py
N1="$D::TestDefaultRunnerProcessGroupCleanup::test_timeout_kills_child_processes"
N2="$G::TestProcessGroupCleanup::test_timeout_kills_child_processes"
M1=$(grep -o 'exec sleep [0-9.]*' "$D" | head -1 | awk '{print $3}')
M2=$(grep -o 'exec sleep [0-9.]*' "$G" | head -1 | awk '{print $3}')
uv run --frozen python -m pytest "$N1" -q > "$A/control-discord.log" 2>&1
echo "control-discord rc=$?"
uv run --frozen python -m pytest "$N2" -q > "$A/control-guard.log" 2>&1
echo "control-guard rc=$?"
"$WT/.venv/bin/python" -c 'import sys, time; time.sleep(float(sys.argv[1]))' "$M1" & C1=$!
sleep 0.3
uv run --frozen python -m pytest "$N1" -q > "$A/decoy-discord.log" 2>&1; RC=$?
kill -9 "$C1" 2>/dev/null
echo "decoy-discord rc=${RC} carrier_pid=${C1}"
grep -E "^E +assert" "$A/decoy-discord.log" | head -1
"$WT/.venv/bin/python" -c 'import sys, time; time.sleep(float(sys.argv[1]))' "$M2" & C2=$!
sleep 0.3
uv run --frozen python -m pytest "$N2" -q > "$A/decoy-guard.log" 2>&1; RC=$?
kill -9 "$C2" 2>/dev/null
echo "decoy-guard rc=${RC} carrier_pid=${C2}"
grep -E "^E +assert" "$A/decoy-guard.log" | head -1
wait 2>/dev/null
