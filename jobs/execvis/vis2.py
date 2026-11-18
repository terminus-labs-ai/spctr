import asyncio, os, sys

TOK = "spc1081-vp-" + "0123456789abcdef"
OUTF = open("/data/worktrees/spctr/spc-1081/jobs/execvis/vis2.txt", "w", buffering=1)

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
            hits.append((e, ex.rsplit("/", 1)[-1], bytes(cl[:60])))
    return hits

async def one(label, cmd, secs):
    p = await asyncio.create_subprocess_shell(cmd, start_new_session=True)
    seen = set()
    end = asyncio.get_event_loop().time() + secs
    while asyncio.get_event_loop().time() < end:
        for h in scan():
            seen.add(h)
        await asyncio.sleep(0.1)
    OUTF.write("%s: %s\n" % (label, sorted(seen)))

async def main():
    OUTF.write("start\n")
    await one("exec-sleep", "exec sleep 1.5 # " + TOK, 1.5)
    await one("sleep-only", "sleep 1.5 # " + TOK, 1.5)
    OUTF.write("done\n")

asyncio.run(main())
