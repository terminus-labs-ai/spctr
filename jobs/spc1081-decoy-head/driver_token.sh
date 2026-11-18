#!/usr/bin/env bash
# Discriminating decoy for the spc-1081 fix. The old driver keyed on the
# legacy literals (9945/9941); a per-run-token fix makes those carriers
# inert. This driver instead starts a carrier whose argv is the token the
# target test emits RIGHT NOW (read from the live /proc entry of the
# test's own child), so ANY host-wide substring scan for that token finds
# the carrier: if the test scanned host-wide it would fail, and if it
# passed the carrier had to be irrelevant (impossible: same token).
# Expected at fixed head: both legs rc=0 while carriers ran.
set -u
WT=/data/worktrees/spctr/spc-1081
A="$WT/jobs/spc1081-decoy-head"
cd "$WT" || exit 2

spy_and_carrier() {
  # $1 = node id. Spawns pytest, watches /proc for a child cmdline
  # carrying a spc1081 token, spawns a carrier with that token, prints carrier pid.
  .venv/bin/python - "$1" <<'PY'
import subprocess, sys, time, os, re, threading

node = sys.argv[1]
token_found = []

def spy():
    pat = re.compile(rb"spc1081-[a-z]+-[0-9a-f]{16}")
    deadline = time.time() + 40
    while time.time() < deadline and not token_found:
        for e in os.listdir("/proc"):
            if not e.isdigit():
                continue
            try:
                cl = open("/proc/%s/cmdline" % e, "rb").read()
            except OSError:
                continue
            m = pat.search(cl)
            if m:
                token_found.append(m.group().decode())
                return
        time.sleep(0.01)

t = threading.Thread(target=spy); t.start()
proc = subprocess.Popen(
    [".venv/bin/python", "-m", "pytest", node, "-q", "-p", "no:cacheprovider"],
    stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
t.join(45)
if not token_found:
    proc.kill(); print("NOTOKEN"); sys.exit(3)
tok = token_found[0]
carrier = subprocess.Popen(
    [".venv/bin/python", "-c", "import sys, time; time.sleep(float(sys.argv[1]))", "300", "#", tok])
rc = proc.wait()
carrier.kill(); carrier.wait()
print("RC=%d CARRIER=%d TOKEN=%s" % (rc, carrier.pid, tok))
PY
}

echo "== discord timeout =="
spy_and_carrier "packages/spctr/tests/test_discord_handler.py::TestDefaultRunnerProcessGroupCleanup::test_timeout_kills_child_processes" > "$A/decoy2-discord.log" 2>&1
tail -1 "$A/decoy2-discord.log"
echo "== guard timeout =="
spy_and_carrier "packages/spctr/tests/test_tool_test_guard.py::TestProcessGroupCleanup::test_timeout_kills_child_processes" > "$A/decoy2-guard.log" 2>&1
tail -1 "$A/decoy2-guard.log"
