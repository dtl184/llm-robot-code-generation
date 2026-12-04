"""GUI backend flow with a scripted stand-in for Claude (no API key needed):
load scene -> generate (bad program) -> run (fails) -> fix (good program) -> run (succeeds, video).

    CAP_SIM_PORT=6013 .venv/bin/python tests/test_gui.py
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gui"))
sys.path.insert(0, str(ROOT / "tests"))
import app as gui  # noqa: E402
from test_libero_loop import BAD, GOOD  # noqa: E402


class FakePlanner(gui.Planner):
    replies = [BAD, GOOD]
    seen = []

    def _ask(self, messages):
        FakePlanner.seen.append(messages[-1]["content"])
        r = FakePlanner.replies.pop(0)
        return r, {"role": "assistant", "content": json.dumps(r)}


gui.Session.planner = lambda self, effort="medium": FakePlanner(gui.ToolLibrary(gui.LIBRARY_DIR), client=object())
c = gui.app.test_client()


def wait():
    while True:
        st = c.get("/api/status").get_json()
        if st["job"]["state"] != "running":
            assert st["job"]["state"] == "done", st["job"]
            return st
        time.sleep(1)


import ref_open_microwave as ref  # noqa: E402
try:
    assert c.post("/api/load", json={"bddl": str(ref.BDDL)}).status_code == 200
    wait()
    c.post("/api/generate", json={"instruction": "", "effort": "low"})
    st = wait()
    a = st["attempt"]
    c.post("/api/run", json={"program": a["program"], "tools": a["tools"]})
    st = wait()
    assert st["last_run"]["error"], "bad program should fail"
    print("run 1 failed as expected:", st["last_run"]["error"].splitlines()[1][:100])
    c.post("/api/fix", json={"effort": "low", "note": "move the mug out of the way first"})
    st = wait()
    assert "It failed" in FakePlanner.seen[-1] and "Note from the operator" in FakePlanner.seen[-1]
    a = st["attempt"]
    assert st["turns"] == 2
    c.post("/api/run", json={"program": a["program"], "tools": a["tools"]})
    st = wait()
    assert st["last_run"]["error"] is None, st["last_run"]["error"]
    v = c.get(st["last_run"]["video"])
    assert v.status_code == 200 and v.mimetype == "video/mp4"
    print("run 2 succeeded:", st["last_run"]["state"]["goal"], "| video", st["last_run"]["video"])
    print("PASS")
finally:
    if gui.S.robot is not None:
        gui.S.robot.close()
