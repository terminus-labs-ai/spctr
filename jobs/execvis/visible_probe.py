"""Ground truth: while `exec sleep N # TOKEN` runs (own session),
which /proc entries carry TOKEN? Raw scan, exe resolved. Then the same
for `sleep N # TOKEN` (no exec, real test idiom)."""
import asyncio, os

TOK = "spc1081-" + "vp-0123456789abcdef-3-VT"

def scan():
    hits = []
    for e in os.listdir("/proc"):
        if not e.isdigit():
            continue
        try:
            cl = open("/proc/%s/cmdline" % e, "rb").read()
            ex = os.readlink("/proc/%s/exe" % e)
        except OSError:
            continue
        if TOK.encode() in cl:
            hits.append((e, ex.split("/")[-1], cl[:60]))
    return hits

async def one(label, cmd, secs):
    p = await asyncio.create_subprocess_shell(cmd, start_new_session=True)
    seen = set()
    for _ in range(int(secs * 10)):
        for h in scan():
            seen.add(h)
        await asyncio.sleep(0.1)
    return label, sorted(seen)

async def main():
    a = await one("exec-sleep", "exec sleep 1.5 # " + TOK, 1.5)
    b = await one("sleep-only", "sleep 1.5 # " + TOK, 1.5)
    c = await one("exec-env-name", "exec env " + TOK + "=1 sleep 1.5", 1.5)
    with open("/data/worktrees/spctr/spc-1081/jobs/execvis/visible.txt", "w") as f:
        for label, seen in (a, b, c):
            f.write("%s: %s\n" % (label, seen))
