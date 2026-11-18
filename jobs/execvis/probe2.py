import asyncio, os

TOK = "spc1081-" + "zz-0123456789abcdef-99-T0"
OUT = "/data/worktrees/spctr/spc-1081/jobs/execvis/result2.txt"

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
            out.append((e, cl[:80]))
    return out

async def main():
    with open(OUT, "w") as f:
        p = await asyncio.create_subprocess_shell(
            "exec sleep 9941 # " + TOK, start_new_session=True)
        for i in range(6):
            await asyncio.sleep(0.15)
            f.write("exec-sleep t=%.2f %s\n" % ((i+1)*0.15, scan()))
            f.flush()
        try:
            os.killpg(p.pid, 9)
        except ProcessLookupError:
            pass
        await p.wait()
        # second: the test_guard fake-python shape
        fake = "/tmp/execprobe/py2"
        open(fake, "w").write("#!/bin/sh\nsleep 0.6\nexec sleep 9941 # " + TOK + "\n")
        os.chmod(fake, 0o755)
        env = dict(os.environ, PATH="/tmp/execprobe:" + os.environ["PATH"])
        q = await asyncio.create_subprocess_shell(
            "py2 -m pytest --collect-only -q 2>&1",
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True)
        for i in range(24):
            await asyncio.sleep(0.1)
            f.write("fake-py t=%.2f %s\n" % ((i+1)*0.1, [(a, b) for a, b in scan() if b.startswith(b'/tmp') or b.startswith(b'sleep')]))
            f.flush()
        try:
            os.killpg(q.pid, 9)
        except ProcessLookupError:
            pass
        await q.wait()

asyncio.run(main())
