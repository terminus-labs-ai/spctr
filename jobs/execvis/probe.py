import asyncio, os, time

TOK = "spc1081-" + "vv-0123456789abcdef-4242-TMPDIR"

def scan():
    out = []
    for e in os.listdir("/proc"):
        if not e.isdigit():
            continue
        try:
            cl = open("/proc/%s/cmdline" % e, "rb").read()
        except OSError:
            continue
        if TOK.encode() in cl:
            out.append((e, cl[:70]))
    return out

async def main():
    with open("/data/worktrees/spctr/spc-1081/jobs/execvis/result.txt", "w") as f:
        p = await asyncio.create_subprocess_shell(
            "exec sleep 9941 # " + TOK, start_new_session=True)
        for i in range(10):
            await asyncio.sleep(0.2)
            f.write("t=%.1f %s\n" % ((i+1)*0.2, scan()))
            f.flush()
        os.killpg(p.pid, 9)
        await p.wait()
