import os, subprocess, time

TOK = "spc1081-" + "aa-0123456789abcdef-7-T1"
OUT = "/data/worktrees/spctr/spc-1081/jobs/execvis/direct.txt"

def scan():
    hits = []
    for e in os.listdir("/proc"):
        if not e.isdigit(): continue
        try: cl = open("/proc/%s/cmdline" % e, "rb").read()
        except OSError: continue
        if TOK.encode() in cl:
            hits.append((e, os.readlink("/proc/%s/exe" % e) if os.path.exists("/proc/%s/exe" % e) else "?", cl[:90]))
    return hits

with open(OUT, "w") as f:
    p = subprocess.Popen(["sh", "-c", "exec sleep 3 # " + TOK])
    t0 = time.time()
    while time.time() - t0 < 4:
        f.write("%.2f %s\n" % (time.time()-t0, scan()))
        f.flush()
        time.sleep(0.4)
    p.wait()
