"""Hand-written reference for the custom closed-microwave task
"pick the mug and place it in the microwave" (libero_tasks/KITCHEN_SCENE6_pick_the_mug_and_place_it_in_the_microwave.bddl):
open the door by its handle, then reuse the mug placement from ref_mug_microwave.py.

    .venv/bin/python examples/ref_open_microwave.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))
from cap import ComposedTool, ToolLibrary  # noqa: E402
from cap.libero_robot import LiberoRobot  # noqa: E402
from cap.planner import Attempt, Planner  # noqa: E402
from ref_mug_microwave import TOOLS as PLACE_TOOLS  # noqa: E402

BDDL = ROOT / "libero_tasks" / "KITCHEN_SCENE6_pick_the_mug_and_place_it_in_the_microwave.bddl"

OPEN_TOOL = ComposedTool("open_hinged_door", '''def open_hinged_door(part, target=None, step=0.12, max_iters=40):
    """Grasp a hinged door's handle and pull it open about its hinge in small closed-loop steps (re-reading the
    door angle and handle each step), rotating the hand with the door. target: joint angle to reach
    (default: 0.15 rad past the edge of the joint's open_range)."""
    j = get_joint(part)
    a, q0 = j["anchor"], j["value"]
    if target is None:
        lo, hi = j["open_range"]
        edge = lo if abs(lo - q0) < abs(hi - q0) else hi
        target = edge + (0.15 if lo > q0 else -0.15)
    sgn = 1.0 if target > q0 else -1.0
    g = grasp_handle(part)
    owner = part.split("_region")[0]
    last = None
    for _ in range(max_iters):
        q = get_joint(part)["value"]
        if (target - q) * sgn <= 0.02:
            break
        if not is_grasping(owner):
            break  # slipped off: finish by pushing below
        if last is not None and abs(q - last) < 0.01:
            break  # arm at the edge of its reach: finish by pushing below
        last = q
        dq = sgn * min(step, abs(target - q))
        h = get_handle_pose(part)
        # rotate the current handle position about the hinge axis by dq
        vx, vy = h.x - a.x, h.y - a.y
        c, s_ = math.cos(dq), math.sin(dq)
        tgt = Pose(a.x + c * vx - s_ * vy, a.y + s_ * vx + c * vy, h.z)
        g_now = get_gripper_pose()
        move_to(tgt + (g_now - h) * 0.5, yaw=g["yaw"] + (q + dq - q0), tilt=g["tilt"], tolerance=0.015)
    open_gripper()
    # back out along the door's current outward normal, then up
    q = get_joint(part)["value"]
    nx, ny, _ = g["normal"]
    c, s_ = math.cos(q - q0), math.sin(q - q0)
    out = Pose(c * nx - s_ * ny, s_ * nx + c * ny, 0)
    move_to(get_gripper_pose() + out * 0.08)
    go_home()
    if (target - get_joint(part)["value"]) * sgn > 0.02:
        # the handle slipped: push the door the rest of the way from its inner face
        swing_door(part, target + sgn * 0.1)
    if not is_open(part):
        raise PrimitiveError(f"{part} not open after pulling (joint {get_joint(part)['value']:.2f})")
''', "open a hinged door by its handle", "ref")

PLACE_TOOL = ComposedTool("place_on_table", '''def place_on_table(obj, grasp_info, x, y):
    """Put a held object down on the table with its center at (x, y), release it and back off upward."""
    off = grasp_info["offset"]
    size = get_bbox(obj)["size"]
    table_z = get_table_z()
    move_to(Pose(x, y, table_z + size[2] / 2 + 0.08) + off)
    move_to(Pose(x, y, table_z + size[2] / 2 + 0.005) + off)
    open_gripper()
    move_by(dz=0.10)
''', "put a held object down on the table", "ref")

PROGRAM = '''
mug = "white_yellow_mug_1"
j = get_joint("microwave_1")
# The door sweeps an arc of radius `width` around its hinge and the arm follows the handle: clear that area first.
a = j["anchor"]
c = get_pose(mug)
if ((c.x - a.x) ** 2 + (c.y - a.y) ** 2) ** 0.5 < j["width"] + 0.2:
    g = pick(mug, lift=0.06)
    place_on_table(mug, g, c.x + 0.10, c.y - 0.25)
    go_home()
open_hinged_door("microwave_1")
region = get_region("microwave_1_heating_region")
n = get_joint("microwave_1")["open_direction"]
g = pick(mug, near=get_pose(mug) + Pose(n[0], n[1], 0) * 0.1, lift=0.12)
off = g["offset"]
size = get_bbox(mug)["size"]
reg_c = region["center"]
half_y = region["half_size"][1]
z = reg_c.z - region["half_size"][2] + size[2] / 2 + 0.015
move_to(Pose(reg_c.x, reg_c.y + n[1] * (half_y + size[1] / 2 + 0.05), z) + off)
front_y = get_bbox("microwave_1")["min"].y if n[1] < 0 else get_bbox("microwave_1")["max"].y
move_to(Pose(reg_c.x, front_y + n[1] * 0.03 - off.y, z) + off)
move_by(dz=-0.012)
open_gripper()
move_by(dz=0.08)
go_home()
push_into(mug, "microwave_1_heating_region", depth=0.09)
'''

if __name__ == "__main__":
    tools = list(PLACE_TOOLS) + [OPEN_TOOL, PLACE_TOOL]
    with LiberoRobot(str(BDDL), video_dir=str(ROOT / "video_rollouts" / "ref_open_microwave")) as robot:
        print(robot.scene_description())
        planner = Planner(ToolLibrary(Path("/tmp") / "cap_ref_lib_unused"), client=object())
        err = planner._try(robot, Attempt("reference", tools, PROGRAM), lambda e: e.state()["success"])
        print("\nRESULT:", "success" if err is None else err)
        print("state:", robot.state())
        print("video:", robot.close_video())
