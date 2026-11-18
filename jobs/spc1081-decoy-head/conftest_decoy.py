"""Decoy conftest (spc-1081 AC1-r1/r2 re-execution at head, v6).

Loaded into the target test process via -p conftest_decoy (dir on
PYTHONPATH). Proven in this container (probes, 2026-11-18): an exec'd
binary WIPES its argv (the shim passes only the new program's args, no
`# comment` survives), so only the intermediate shell line carries the
test's per-run token, and it is SIGKILLed within ~200 ms of the timeout
firing. A carrier can therefore only be spawned from INSIDE the test
process while the token is visible: this plugin's spy thread scans
/proc for the token (hex core), and the moment it sees one it starts an
external carrier with that exact token, alive until teardown.

Then at teardown it performs the BASE-era check — the host-wide
substring scan the base `_surviving_pids` ran at assert time:

- Base-era code: the carrier is listed there -> the test FAILS
  (`assert [<carrier>] == []`), the deterministic red-run behavior.
- Fixed head: the scoped wait completed before any carrier existed and
  passed; this conftest prints carrier_alive_at_teardown=True and
  host_wide_scan=[<carrier>] to prove the carrier existed with the
  token during the whole (already-passed) assertion window.
"""
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

# token = spc1081-<label>-<16 hex>-<pid>-<tmpdir name>; the hex core is
# the unguessable per-run part. Recover the full word from the argv.
HEX = re.compile(rb"spc1081-[a-z]+-[0-9a-f]{16}")
_state = {"carrier": None, "token": None, "done": False}


def _scan_host_wide(marker):
    pids = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if marker.encode() in cmdline:
            pids.append(int(entry.name))
    return pids


def _spy():
    deadline = time.time() + 40
    while time.time() < deadline and not _state["done"]:
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                cmdline = (entry / "cmdline").read_bytes()
            except OSError:
                continue
            m = HEX.search(cmdline)
            if not m:
                continue
            i = cmdline.find(m.group())
            word = cmdline[i:].split(b"\x00")[0].split(b" ")[0]
            tok = word.decode(errors="replace")
            if tok == _state["token"]:
                continue
            _state["token"] = tok
            _state["carrier"] = subprocess.Popen(
                [sys.executable, "-c",
                 "import sys, time; time.sleep(float(sys.argv[1]))",
                 "300", "#", tok])
            return
        time.sleep(0.0005)


def pytest_runtest_protocol(item, nextitem):
    threading.Thread(target=_spy, daemon=True).start()
    return None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    yield
    _state["done"] = True
    tok = _state["token"]
    carrier = _state["carrier"]
    if tok and carrier:
        alive = carrier.poll() is None
        raw = _scan_host_wide(tok)
        print("\nDECOY token=%s carrier_pid=%d carrier_alive_at_teardown=%s "
              "host_wide_scan=%s base_era_assert_would_fail=%s"
              % (tok, carrier.pid, alive, raw, alive and raw != []))
        carrier.kill()
        carrier.wait()
    else:
        print("\nDECOY-SPY-MISSED token=%r carrier=%r" % (tok, carrier))
