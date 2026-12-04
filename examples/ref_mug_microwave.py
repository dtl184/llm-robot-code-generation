"""Hand-written reference: an LLM-style program for libero_10
"put the yellow and white mug in the microwave and close it", using only the served primitives.

It runs through the same validator/executor as LLM output, so it doubles as an end-to-end test
of the LIBERO server + client (no API key needed):

    .venv/bin/python examples/ref_mug_microwave.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cap import ComposedTool, ToolLibrary  # noqa: E402
from cap.libero_robot import LiberoRobot  # noqa: E402
from cap.planner import Attempt, Planner  # noqa: E402

BDDL = ("/home/train/libero_x_eval/LIBERO-X/libero/libero/bddl_files/libero_10/"
        "KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it.bddl")

TOOLS = [
    ComposedTool("pick", '''def pick(obj, near=None, lift=0.10):
    """Grasp obj from above and lift it by `lift` meters; returns the grasp info from grasp()."""
    g = grasp(obj, near=near)
    move_by(dz=lift)
    if not is_grasping(obj):
        raise PrimitiveError(f"dropped {obj} while lifting")
    return g
''', "pick up an object", "ref"),
    ComposedTool("push_into", '''def push_into(obj, region, depth):
    """With the gripper horizontal, push `obj` along the region's opening direction until its center is `depth` m
    past the region's front edge. Assumes obj sits just inside the opening and the gripper holds nothing."""
    parts = [p for p in get_articulated_parts() if region.startswith(p)]
    n = get_joint(parts[0])["open_direction"]          # outward normal of the opening
    c = get_pose(obj)
    size = get_bbox(obj)["size"]
    r = Pose(*get_region(region)["half_size"])
    reg = get_region(region)["center"]
    yaw = math.atan2(-n[1], -n[0])                     # point into the opening
    half = abs(size[0] * n[0]) / 2 + abs(size[1] * n[1]) / 2
    z = c.z
    close_gripper()
    start = Pose(c.x + n[0] * (half + 0.10), c.y + n[1] * (half + 0.10), z)
    move_to(start.offset(dz=0.10), yaw=yaw, tilt=0.0)
    move_to(start.offset(dz=0.05), yaw=yaw, tilt=math.pi / 2)
    move_to(start, yaw=yaw, tilt=math.pi / 2)
    front = Pose(reg.x + n[0] * abs(r[0] * n[0] + r[1] * n[1]), reg.y + n[1] * abs(r[0] * n[0] + r[1] * n[1]), z)
    goal = Pose(front.x - n[0] * depth, front.y - n[1] * depth, z)
    move_to(Pose(goal.x + n[0] * (half + 0.01), goal.y + n[1] * (half + 0.01), z), yaw=yaw, tilt=math.pi / 2)
    move_to(start, yaw=yaw, tilt=math.pi / 2)
    go_home()
''', "push object deeper into a container opening", "ref"),
    ComposedTool("swing_door", '''def swing_door(part, target, radius=0.15, steps=10):
    """Swing a hinged door to joint angle `target` (rad) by pushing the door panel with the closed gripper's
    fingertips along an arc about the hinge, 4.5 cm below the panel's top edge (the wider hand stays above it)."""
    j = get_joint(part)
    a, q0 = j["anchor"], j["value"]
    e, nrm = j["edge_direction"], j["normal"]
    z = j["top_z"] - 0.045
    sgn = 1.0 if target > q0 else -1.0
    # opening moves the panel toward its outward normal: push from the side it moves away from
    opening = (target - q0) * (sum(j["open_range"]) - sum(j["closed_range"])) > 0
    side = -1.0 if opening else 1.0
    standoff = j["thickness"] / 2 + 0.013
    close_gripper()
    def at(q, extra=0.0):
        c, s_ = math.cos(q - q0), math.sin(q - q0)
        ex, ey = c * e[0] - s_ * e[1], s_ * e[0] + c * e[1]
        nx, ny = c * nrm[0] - s_ * nrm[1], s_ * nrm[0] + c * nrm[1]
        off = j["face_offset"] + side * (standoff - extra)
        return Pose(a.x + radius * ex + off * nx, a.y + radius * ey + off * ny, z)
    move_to(at(q0).offset(dz=0.12), yaw=0.0, tilt=0.0)
    move_to(at(q0))
    for k in range(1, steps + 1):
        q = q0 + (target - q0) * k / steps
        try:
            move_to(at(q, extra=0.02), tolerance=0.02)
        except PrimitiveError:
            pass  # the door resists a bit near the end; keep sweeping
    move_by(dz=0.12)
    go_home()
    return get_joint(part)["value"]
''', "swing a hinged door to a target angle", "ref"),
]

PROGRAM = '''
mug = "white_yellow_mug_1"
region = get_region("microwave_1_heating_region")
n = get_joint("microwave_1")["open_direction"]
mug_c = get_pose(mug)
# hold the mug on the side facing out of the microwave
g = pick(mug, near=mug_c + Pose(n[0], n[1], 0) * 0.1, lift=0.12)
off = g["offset"]
size = get_bbox(mug)["size"]
reg_c = region["center"]
half_y = region["half_size"][1]
floor = reg_c.z - region["half_size"][2]
z = floor + size[2] / 2 + 0.015
# stage in front of the opening, then slide in until the gripper is at the opening's edge
stage = Pose(reg_c.x, reg_c.y + n[1] * (half_y + size[1] / 2 + 0.05), z)
move_to(stage + off)
# the hand can't pass the microwave's front face (the top panel is in the way): stop the gripper 3 cm before it
front_y = get_bbox("microwave_1")["min"].y if n[1] < 0 else get_bbox("microwave_1")["max"].y
inside = Pose(reg_c.x, front_y + n[1] * 0.03 - off.y, z)
move_to(inside + off)
move_by(dz=-0.012)
open_gripper()
move_by(dz=0.08)
go_home()
push_into(mug, "microwave_1_heating_region", depth=0.09)
swing_door("microwave_1", target=0.02)
'''

if __name__ == "__main__":
    video = Path(__file__).resolve().parents[1] / "video_rollouts" / "ref_mug_microwave"
    with LiberoRobot(BDDL, video_dir=str(video)) as robot:
        planner = Planner(ToolLibrary(Path("/tmp") / "cap_ref_lib_unused"), client=object())
        err = planner._try(robot, Attempt("reference", TOOLS, PROGRAM), lambda e: e.state()["success"])
        print("\nRESULT:", "success" if err is None else err)
        print("state:", robot.state())
        print("video:", robot.close_video())
