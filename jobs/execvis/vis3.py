import asyncio, os

TOK = "spc1081-v3-" + "0123456789abcdef"
OUTF = open("/data/worktrees/spctr/spc-1081/jobs/execvis/vis3.txt", "w", buffering=1)

def scan():
    hits = []
    for e in os.listdir("/proc"):
        if not e.isdigit():
            continue
        try:
            cl = open("/proc/%s/cmdline" % e, "rb").read()
        except OSError:
            continue
        if TOK.encode() in cl:
            hits.append((e, bytes(cl[:70])))
    return hits

async def main():
    p = await asyncio.create_subprocess_shell(
        "exec sleep 2 # " + TOK, start_new_session=True)
    await asyncio.sleep(0.3)
    OUTF.write("hits: %s\n" % (scan(),))
    await p.wait()

asyncio.run(main())
    OUTF.write("pgrep: %s\n" % os.popen("pgrep -f '" + TOK + "' | tr '\\n' ' '").read())
