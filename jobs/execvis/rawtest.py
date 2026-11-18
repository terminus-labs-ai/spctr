import os, subprocess, time, re

TOK = "spc1081-" + "rt-" + "0123456789abcdef"
OUT = "/data/worktrees/spctr/spc-1081/jobs/execvis/rawtest.txt"
HEX = re.compile(rb"spc1081-[a-z]+-[0-9a-f]{16}")

def scan():
    hits = []
    for e in os.listdir("/proc"):
        if not e.isdigit(): continue
        try: cl = open("/proc/%s/cmdline" % e, "rb").read()
        except OSError: continue
        if TOK.encode() in cl:
            hits.append((e, bytes(cl[:90])))
    return hits

with open(OUT, "w", buffering=1) as f:
    # 1. direct shell exec
    p = subprocess.Popen(["sh", "-c", "exec sleep 2 # " + TOK])
    time.sleep(0.2)
    f.write("direct-exec: %s\n" % (scan(),))
    p.wait()
    # 2. the fake python (literal test shape)
    fake = "/data/worktrees/spctr/spc-1081/jobs/execvis/python"
    open(fake, "w").write("#!/bin/sh\nsleep 1\nexec sleep 9941 # " + TOK + "\n")
    os.chmod(fake, 0o755)
    env = dict(os.environ, PATH=os.path.dirname(fake) + ":" + os.environ["PATH"])
    q = subprocess.Popen("cd /tmp && python -m pytest --collect-only -q 2>&1",
                         shell=True, env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    seen = []
    t0 = time.time()
    while time.time() - t0 < 3:
        s = scan()
        if s: seen.append((round(time.time()-t0,2), s))
        time.sleep(0.0005)
    f.write("fake-python hits(%d): %s\n" % (len(seen), seen[:3]))
    q.kill(); q.wait()
