"""Ground-truth probe: after `sh -c 'exec sleep 9941 # <token>'` runs,
which /proc entries carry <token> (raw scan, zombies marked)?"""
import asyncio, os, sys, time

TOKEN = "spc1081-ex-" + "0123456789abcdef"

def raw_scan():
    out = []
    for e in os.listdir("/proc"):
        if not e.isdigit():
            continue
        try:
            cl = open("/proc/%s/cmdline" % e, "rb").read()
            st = open("/proc/%s/stat" % e).read()
        except OSError:
            continue
        if TOKEN.encode() in cl:
            out.append((e, st.rpartition(") ")[2].split()[0], cl[:80]))
    return out

async def main():
    p = await asyncio.create_subprocess_shell(
        "exec sleep 9941 # " + TOKEN, start_new_session=True)
    for i in range(8):
        await asyncio.sleep(0.25)
        print("t=%.2f" % ((i+1)*0.25), raw_scan(), flush=True)
    os.killpg(p.pid, 9)
    await p.wait()

asyncio.run(main())
