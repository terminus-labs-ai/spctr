import sys, threading, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "decoypkg_src"))
import conftest_decoy as cd

cd.pytest_runtest_protocol(None, None)
orig = cd._wait_sleep = time.sleep

def probe():
    time.sleep(0.1)

t = threading.Thread(target=probe, daemon=True)
orig(0.5)  # let the test body phase run
print("token after 0.5s:", cd._state["token"])
