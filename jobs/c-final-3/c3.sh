cd /data/worktrees/spctr/spc-1081
D="packages/spctr/tests/test_discord_handler.py::TestDefaultRunnerProcessGroupCleanup::test_timeout_kills_child_processes"
G="packages/spctr/tests/test_tool_test_guard.py::TestProcessGroupCleanup::test_timeout_kills_child_processes"
for r in 1 2; do
  for i in 1 2 3; do
    (uv run --frozen python -m pytest "$D" -q >/tmp/c3_d_${r}_${i}.out 2>&1; echo $? >/tmp/c3_d_${r}_${i}.rc) &
    (uv run --frozen python -m pytest "$G" -q >/tmp/c3_g_${r}_${i}.out 2>&1; echo $? >/tmp/c3_g_${r}_${i}.rc) &
  done
  wait
done
echo "=== round results ==="
for f in /tmp/c3_*.rc; do echo "$f: $(cat $f)"; done
fails=0; for f in /tmp/c3_*.rc; do [ "$(cat $f)" != "0" ] && fails=$((fails+1)); done; echo "total_failures=$fails"
