import asyncio, sys, threading, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "decoypkg_src"))
import conftest_decoy as cd

# same shape as test_discord_handler cleanup test, 2x slower so timing is visible
async def main():
    t = threading.Thread(target=cd._spy, daemon=True)
    t.start()
    t0 = time.time()
    try:
        await cd_async_exec()
    except TimeoutError:
        pass
    yield
async def cd_async_exec():
    from spctr.interfaces.discord.handler import _default_runner
    await _default_runner(["sh", "-c", "exec sleep 1.5 # spc1081-discord-to-deadbeefdeadbeef-9999-tprobe"], 0.5)

async def run():
    t = threading.Thread(target=cd._spy, daemon=True)
    t.start()
    t0 = time.time()
    try:
        from spctr.interfaces.discord.handler import _default_runner
        await _default_runner(["sh", "-c", "exec sleep 1.5 # spc1081-discord-to-deadbeefdeadbeef-9999-tprobe"], 0.5)
    except TimeoutError:
        pass
    el = time.time() - t0
    time.sleep(0.2)
    print("test body took %.3fs; spy token=%r carrier=%s" % (el, cd._state["token"], cd._state["carrier"] and cd._state["carrier"].pid))
    if cd._state["carrier"]:
        cd._state["carrier"].kill(); cd._state["carrier"].wait()

asyncio.run(run())
