"""Primitive robot actions exposed to the LLM.

A `RobotAPI` subclass declares primitives with the `@primitive` decorator. The
decorator records each function's signature and docstring so the prompt
builder can show the LLM exactly what it may call. To target a real robot or a
simulator (robosuite / LIBERO / ROS), subclass `RobotAPI` and implement the same
primitives; nothing else in the pipeline needs to change.
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Callable


class PrimitiveError(RuntimeError):
    """Raised by a primitive when an action is physically impossible / fails."""


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    z: float

    def offset(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> "Pose":
        return Pose(self.x + dx, self.y + dy, self.z + dz)

    # vector arithmetic: p + q, p - q, p * 2.0, -p, iteration (x, y, z = p), indexing p[0]
    def __add__(self, o) -> "Pose":
        ox, oy, oz = o
        return Pose(self.x + ox, self.y + oy, self.z + oz)

    __radd__ = __add__

    def __sub__(self, o) -> "Pose":
        ox, oy, oz = o
        return Pose(self.x - ox, self.y - oy, self.z - oz)

    def __rsub__(self, o) -> "Pose":
        ox, oy, oz = o
        return Pose(ox - self.x, oy - self.y, oz - self.z)

    def __mul__(self, k: float) -> "Pose":
        return Pose(self.x * k, self.y * k, self.z * k)

    __rmul__ = __mul__

    def __neg__(self) -> "Pose":
        return Pose(-self.x, -self.y, -self.z)

    def __iter__(self):
        return iter((self.x, self.y, self.z))

    def __getitem__(self, i):
        return (self.x, self.y, self.z)[i]

    def __len__(self):
        return 3

    def norm(self) -> float:
        return (self.x ** 2 + self.y ** 2 + self.z ** 2) ** 0.5

    def dist(self, other: "Pose") -> float:
        return ((self.x - other.x) ** 2 + (self.y - other.y) ** 2 + (self.z - other.z) ** 2) ** 0.5


def primitive(fn: Callable) -> Callable:
    fn.__is_primitive__ = True
    return fn


class RobotAPI:
    """Base class. Subclasses define methods decorated with @primitive."""

    def primitives(self) -> dict[str, Callable]:
        out = {}
        for name in dir(self):
            attr = getattr(self, name)
            if callable(attr) and getattr(attr, "__is_primitive__", False):
                out[name] = attr
        return out

    def describe_primitives(self) -> str:
        lines = []
        for name, fn in sorted(self.primitives().items()):
            sig = inspect.signature(fn)
            doc = inspect.getdoc(fn) or ""
            lines.append(f"def {name}{sig}:\n    \"\"\"{doc}\"\"\"")
        return "\n\n".join(lines)

    def scene_description(self) -> str:
        """Short text description of what the robot currently perceives."""
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Mock symbolic world: lets the whole pipeline run with no simulator.
# ---------------------------------------------------------------------------

REACH_TOL = 0.03


class MockKitchen(RobotAPI):
    """Table with a mug, a microwave (hinged door + handle) and a drawer."""

    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.ee = Pose(0.0, 0.0, 0.5)
        self.gripper_open = True
        self.holding: str | None = None
        self.objects = {
            "mug": Pose(0.40, -0.20, 0.05),
            "apple": Pose(0.35, 0.10, 0.04),
        }
        self.containers = {
            # interior pose, door handle pose, door open?
            "microwave": {"interior": Pose(0.60, 0.30, 0.15), "handle": Pose(0.45, 0.42, 0.15), "open": False},
            "drawer": {"interior": Pose(0.30, -0.45, 0.10), "handle": Pose(0.30, -0.30, 0.10), "open": False},
        }
        self.contents: dict[str, str | None] = {"mug": None, "apple": None}
        self.log: list[str] = []

    # -- helpers ----------------------------------------------------------
    def _say(self, msg: str) -> None:
        self.log.append(msg)
        if self.verbose:
            print(f"  [robot] {msg}")

    def _handle_owner(self) -> str | None:
        for name, c in self.containers.items():
            if self.holding == f"{name}_handle":
                return name
        return None

    def scene_description(self) -> str:
        objs = ", ".join(self.objects)
        conts = ", ".join(f"{n} (door {'open' if c['open'] else 'closed'}, handle: '{n}_handle')"
                          for n, c in self.containers.items())
        return f"Graspable objects: {objs}. Articulated containers: {conts}. Gripper starts open and empty."

    # -- perception ---------------------------------------------------------
    @primitive
    def get_object_names(self) -> list[str]:
        """Return names of all detected objects, containers and handles."""
        return list(self.objects) + list(self.containers) + [f"{n}_handle" for n in self.containers]

    @primitive
    def get_pose(self, name: str) -> Pose:
        """Return the current Pose(x, y, z) of an object or a handle (e.g. 'microwave_handle').
        For a container name (e.g. 'microwave') returns the pose of its interior, suitable for placing."""
        if name in self.objects:
            return self.objects[name]
        if name in self.containers:
            return self.containers[name]["interior"]
        if name.endswith("_handle") and name[:-7] in self.containers:
            return self.containers[name[:-7]]["handle"]
        raise PrimitiveError(f"unknown object '{name}'")

    @primitive
    def is_open(self, container: str) -> bool:
        """Return True if the container's door/drawer is open."""
        if container not in self.containers:
            raise PrimitiveError(f"'{container}' is not an articulated container")
        return self.containers[container]["open"]

    @primitive
    def is_holding(self) -> str | None:
        """Return the name of what the gripper holds (object or handle), or None."""
        return self.holding

    # -- motion -------------------------------------------------------------
    @primitive
    def move_to(self, pose: Pose) -> None:
        """Move the end effector in free space to `pose`. Fails if the target is inside
        a closed container. A held object moves with the gripper."""
        for name, c in self.containers.items():
            if pose.dist(c["interior"]) < 0.08 and not c["open"]:
                raise PrimitiveError(f"collision: {name} is closed, cannot reach inside")
        if self._handle_owner() is not None:
            raise PrimitiveError("cannot free-move while grasping a handle; release it first")
        self.ee = pose
        if self.holding in self.objects:
            self.objects[self.holding] = pose
        self._say(f"move_to({pose.x:.2f}, {pose.y:.2f}, {pose.z:.2f})")

    @primitive
    def open_gripper(self) -> None:
        """Open the gripper, releasing anything held. A released object stays where it is
        (inside a container if the gripper is inside one)."""
        if self.holding in self.objects:
            obj = self.holding
            self.contents[obj] = None
            for name, c in self.containers.items():
                if self.ee.dist(c["interior"]) < REACH_TOL:
                    self.contents[obj] = name
            self._say(f"released {obj}" + (f" inside {self.contents[obj]}" if self.contents[obj] else ""))
        elif self.holding:
            self._say(f"released {self.holding}")
        self.holding = None
        self.gripper_open = True

    @primitive
    def close_gripper(self) -> None:
        """Close the gripper. Grasps an object or handle if the end effector is at its pose."""
        if not self.gripper_open:
            raise PrimitiveError("gripper is already closed")
        self.gripper_open = False
        for name, p in self.objects.items():
            if self.ee.dist(p) < REACH_TOL:
                self.holding = name
                self.contents[name] = None
                self._say(f"grasped {name}")
                return
        for name, c in self.containers.items():
            if self.ee.dist(c["handle"]) < REACH_TOL:
                self.holding = f"{name}_handle"
                self._say(f"grasped {name}_handle")
                return
        self._say("closed gripper on nothing")

    @primitive
    def pull(self, distance: float) -> None:
        """Pull the currently grasped handle toward the robot by `distance` meters.
        Opens the attached door/drawer if distance >= 0.15. Requires grasping a handle."""
        owner = self._handle_owner()
        if owner is None:
            raise PrimitiveError("pull() requires grasping a handle")
        c = self.containers[owner]
        c["handle"] = c["handle"].offset(dx=-distance)
        self.ee = c["handle"]
        if distance >= 0.15:
            c["open"] = True
        self._say(f"pulled {owner} handle {distance:.2f}m -> {'open' if c['open'] else 'still closed'}")

    @primitive
    def push(self, distance: float) -> None:
        """Push the currently grasped handle away from the robot by `distance` meters.
        Closes the attached door/drawer if distance >= 0.15. Requires grasping a handle."""
        owner = self._handle_owner()
        if owner is None:
            raise PrimitiveError("push() requires grasping a handle")
        c = self.containers[owner]
        c["handle"] = c["handle"].offset(dx=distance)
        self.ee = c["handle"]
        if distance >= 0.15:
            c["open"] = False
        self._say(f"pushed {owner} handle {distance:.2f}m -> {'open' if c['open'] else 'closed'}")

    # -- for evaluation (not exposed to the LLM) ----------------------------
    def state(self) -> dict:
        return {
            "holding": self.holding,
            "contents": dict(self.contents),
            "open": {n: c["open"] for n, c in self.containers.items()},
        }
