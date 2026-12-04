"""Offline end-to-end test of the planner loop on LIBERO with a scripted stand-in for the LLM.

Attempt 1 is a wrong program (reaches into the closed microwave); attempt 2 is the hand-verified
reference. Checks: the failure is caught and fed back, the scene resets between attempts, the
BDDL goal is reached, and the new tools are saved to the library. No API key needed.

    .venv/bin/python tests/test_libero_loop.py
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))
from cap import ToolLibrary  # noqa: E402
from cap.libero_robot import LiberoRobot  # noqa: E402
from cap.planner import Planner  # noqa: E402
import ref_open_microwave as ref  # noqa: E402

BAD = {"plan": "go straight in", "new_tools": [], "program":
       'g = grasp("white_yellow_mug_1")\nmove_to(get_region("microwave_1_heating_region")["center"])\nopen_gripper()'}
GOOD = {"plan": "clear the door path, open the door, place the mug, push it in",
        "new_tools": [{"name": t.name, "description": t.description, "code": t.code}
                      for t in [*ref.PLACE_TOOLS, ref.OPEN_TOOL, ref.PLACE_TOOL]],
        "program": ref.PROGRAM}


class ScriptedPlanner(Planner):
    def __init__(self, *a, replies, **k):
        super().__init__(*a, client=object(), **k)
        self.replies, self.seen = list(replies), []

    def _ask(self, messages):
        self.seen.append(messages[-1]["content"])
        reply = self.replies.pop(0)
        return reply, {"role": "assistant", "content": json.dumps(reply)}


if __name__ == "__main__":
    lib_dir = Path(tempfile.mkdtemp(prefix="cap_lib_"))
    video = ROOT / "video_rollouts" / "test_libero_loop"
    with LiberoRobot(str(ref.BDDL), video_dir=str(video), verbose=False) as robot:
        planner = ScriptedPlanner(ToolLibrary(lib_dir), replies=[BAD, GOOD])
        res = planner.solve(robot.language, make_env=robot.reset, success_fn=lambda e: e.state()["success"],
                            log=lambda s: None)
        print("attempt errors:", [a.error.splitlines()[0] if a.error else None for a in res.attempts])
        print("feedback sent to the LLM after attempt 1:\n ", planner.seen[1][:400].replace("\n", "\n  "))
        print("final state:", robot.state()["goal"], "| library:", sorted(ToolLibrary(lib_dir).tools))
        print("videos:", sorted(p.name for p in video.glob("*.mp4")))
        assert res.success and len(res.attempts) == 2
        assert "PrimitiveError" in planner.seen[1]
        assert set(ToolLibrary(lib_dir).tools) == {"pick", "push_into", "swing_door", "open_hinged_door",
                                                   "place_on_table"}
    print("PASS")
