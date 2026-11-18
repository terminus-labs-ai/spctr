import subprocess, time, os
TOK = "spc1081-" + "mincore-0123456789abcdef"
p = subprocess.Popen(["sh", "-c", "exec sleep 5 # " + TOK])
for i in range(15):
    time.sleep(0.35)
    hits = []
    for e in os.listdir("/proc"):
        if not e.isdigit(): continue
        try:
            cl = open("/proc/%s/cmdline" % e, "rb").read()
            ex = os.readlink("/proc/%s/exe" % e)
        except OSError:
            continue
        if TOK.encode() in cl:
            hits.append((e, ex, cl[:80]))
    print("%.2f %s" % (time.time() % 100, hits), flush=True)
p.wait()
