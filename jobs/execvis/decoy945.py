"""AC1-r1 exact reproduction against head: while the discord timeout
cleanup test runs, keep a live carrier whose cmdline is
`sleep 9945` (the base-era marker, in sleep's ARGV — the strongest
carrier the base code could see). Print any /proc entry carrying the
test's emitted token to check token visibility too."""
import asyncio, os, re, subprocess, sys, threading, time

OUT = open("/data/worktrees/spctr/spc-1081/jobs/execvis/decoy945.txt", "w", buffering=1)
HEX = re.compile(rb"spc1081-[a-z]+-[0-9a-f]{16}")
CARRIED = b"9945"

def scan(carried):
    hits = []
    for e in os.listdir("/proc"):
        if not e.isdigit(): continue
        try: cl = open("/proc/%s/cmdline" % e, "rb").read()
        except OSError: continue
        if carried in cl:
            hits.append((e, bytes(cl[:90])))
    return hits

token_hits = []
def spy():
    t0 = time.time()
    while time.time() - t0 < 25:
        for e in os.listdir("/proc"):
            if not e.isdigit(): continue
            try: cl = open("/proc/%s/cmdline" % e, "rb").read()
            except OSError: continue
            if HEX.search(cl) and b"/bin/sh" in cl:
                token_hits.append((round(time.time()-t0,2), bytes(cl[:120])))
                return
        time.sleep(0.0004)

t = threading.Thread(target=spy, daemon=True)
t.start()
carrier = subprocess.Popen(["/usr/bin/env", "sleep", "60"])  # placeholder pid
# real carrier: sh -c 'exec sleep 60' argv carries "sleep" and "60"; we need
# the literal 9945 in argv: use python carrier with 9945 as argv value.
carrier.kill()
carrier = subprocess.Popen([sys.executable, "-c",
    "import sys, time; time.sleep(float(sys.argv[1]))", "9945"])
time.sleep(0.3)
OUT.write("carrier scan for 9945: %s\n" % (scan(CARRIED),))
rc = subprocess.run([sys.executable, "-m", "pytest",
    "tests/test_discord_handler.py::TestDefaultRunnerProcessGroupCleanup::test_timeout_kills_child_processes",
    "-q", "-p", "no:cacheprovider"], cwd="/data/worktrees/spctr/spc-1081/packages/spctr",
    capture_output=True)
t.join(26)
carrier.kill(); carrier.wait()
OUT.write("discord test rc=%s\n" % rc.returncode)
OUT.write(rc.stdout.decode()[-300:])
OUT.write("token spy hits: %s\n" % token_hits[:3])
