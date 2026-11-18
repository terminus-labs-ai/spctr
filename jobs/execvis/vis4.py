import asyncio, os

TOK = "spc1081-v4-" + "0123456789abcdef"
OUTF = open("/data/worktrees/spctr/spc-1081/jobs/execvis/vis4.txt", "w", buffering=1)

def scan():
    hits = []
    for e in os.listdir("/proc"):
        if not e.isdigit(): continue
        try: cl = open("/proc/%s/cmdline" % e, "rb").read()
        except OSError: continue
        if TOK.encode() in cl:
            hits.append((e, bytes(cl[:80])))
    return hits

async def main():
    p = await asyncio.create_subprocess_shell(
        "sleep 2 # " + TOK, start_new_session=True)
    for i in range(30):
        OUTF.write("%d %s\n" % (i, scan()))
        await asyncio.sleep(0.1)

asyncio.run(main())
