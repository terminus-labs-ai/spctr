import os, subprocess, time
TOK = "spc1081-" + "a0-" + "0123456789abcdef"
OUT = "/data/worktrees/spctr/spc-1081/jobs/execvis/argv0.txt"
with open(OUT, "w") as f:
    p = subprocess.run(["sh", "-c", "exec -a " + TOK + " sleep 2"])
    f.write("rc=%s err above\n" % p.returncode)
    f.flush()
