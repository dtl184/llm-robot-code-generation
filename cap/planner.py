"""LLM program synthesis: prompt -> (new composed tools + program) -> execute -> repair."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable

from . import executor
from .library import ComposedTool, ToolLibrary
from .llm import CLAUDE_MODEL as MODEL, ClaudeLLM
from .primitives import RobotAPI

SYSTEM = """You write Python robot programs by composing a fixed set of primitive actions.

You are given:
- PRIMITIVES: the only low-level robot functions that exist.
- TOOL LIBRARY: higher-level functions previously composed from primitives. Reuse them.
- A scene description and a natural-language instruction.

Respond with:
- plan: a short numbered plan of the steps.
- new_tools: zero or more NEW reusable functions. Create one when a sub-behavior is general and
  likely to recur (e.g. pick(obj), open_container(name), place_in(obj, container)). Each `code`
  must be exactly one top-level `def`, with a one-line docstring, calling only primitives,
  library tools, other new tools, `Pose`, and basic builtins. Parameterize on object names; never
  hard-code an object a caller could vary. Do not re-create a tool that already exists under
  another name; do not redefine a library tool unless it is broken (then reuse its exact name).
- program: the top-level script that performs the instruction, mostly calls to tools.

The robot may be a physics simulator: primitives can fail (blocked motion, missed grasp) and raise
PrimitiveError with a message naming what was touched. Leave clearance around fixtures, check results
(e.g. is_grasping, is_open) where it matters, and mind what the arm sweeps through on the way.

Rules: no imports, no file/network access, no private attributes. Query poses with get_pose
instead of assuming coordinates. Keep programs straight-line where possible; check state (e.g.
is_open) only where it actually changes the action. If an attempt fails you'll get the error
and the robot is reset to the initial scene; return a corrected full response."""

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "plan": {"type": "string"},
        "new_tools": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                    "code": {"type": "string"},
                },
                "required": ["name", "description", "code"],
                "additionalProperties": False,
            },
        },
        "program": {"type": "string"},
    },
    "required": ["plan", "new_tools", "program"],
    "additionalProperties": False,
}


@dataclass
class Attempt:
    plan: str
    new_tools: list[ComposedTool]
    program: str
    error: str | None = None


@dataclass
class Result:
    success: bool
    attempts: list[Attempt] = field(default_factory=list)
    env: RobotAPI | None = None


class Planner:
    """`llm`: a backend from cap.llm (ClaudeLLM, OpenAICompatLLM). Default: Claude.
    (`client`/`model`/`effort` build a ClaudeLLM, for backwards compatibility.)"""

    def __init__(self, library: ToolLibrary, client=None, model: str = MODEL, effort: str = "medium", llm=None):
        self.library = library
        self._llm = llm
        self._claude_args = dict(client=client, model=model, effort=effort)
        self.model, self.effort = model, effort

    @property
    def llm(self):
        if self._llm is None:  # created lazily so validation-only use needs no API client
            self._llm = ClaudeLLM(**self._claude_args)
        return self._llm

    # -- LLM call -------------------------------------------------------------
    def _ask(self, messages: list) -> tuple[dict, dict]:
        """Returns (parsed response, assistant message to append to `messages`)."""
        return self.llm.ask(SYSTEM, messages, RESPONSE_SCHEMA)

    def _user_prompt(self, env: RobotAPI, instruction: str) -> str:
        return (
            f"PRIMITIVES:\n{env.describe_primitives()}\n\n"
            f"Also available: class Pose(x, y, z) (a 3-vector: supports p + q, p - q, p * k, -p, p[i], "
            f"x, y, z = p, .x/.y/.z, .offset(dx=0, dy=0, dz=0), .dist(other), .norm()); "
            f"`math` (sin, cos, atan2, pi, ...); exception PrimitiveError.\n\n"
            f"TOOL LIBRARY:\n{self.library.describe()}\n\n"
            f"SCENE: {env.scene_description()}\n\n"
            f"INSTRUCTION: {instruction}"
        )

    # -- validation + execution ------------------------------------------------
    def _try(self, env: RobotAPI, attempt: Attempt, success_fn: Callable[[RobotAPI], bool] | None) -> str | None:
        prims = env.primitives()
        ns = executor.build_namespace(prims)
        known = set(prims) | set(self.library.tools) | {t.name for t in attempt.new_tools} | {"Pose", "PrimitiveError", "math"}

        for t in attempt.new_tools:
            if t.name in prims:
                return f"new tool '{t.name}' shadows a primitive; choose another name"
        # Define library tools first, then new ones (new ones may override a broken library tool).
        tools = {**self.library.tools, **{t.name: t for t in attempt.new_tools}}
        for t in tools.values():
            try:
                tree = executor.check_code(t.code, known, only_function_defs=True)
            except executor.CodeRejected as e:
                return f"tool '{t.name}' rejected: {e}"
            if len(tree.body) != 1 or tree.body[0].name != t.name:
                return f"tool '{t.name}' must define exactly one function named '{t.name}'"
            err = executor.run(t.code, ns, filename=f"<llm_tool:{t.name}>")
            if err:
                return f"defining tool '{t.name}' failed: {err}"
        try:
            executor.check_code(attempt.program, known)
        except executor.CodeRejected as e:
            return f"program rejected: {e}"

        err = executor.run(attempt.program, ns)
        if err:
            return f"runtime error:\n{err}"
        if success_fn is not None and not success_fn(env):
            state = env.state() if hasattr(env, "state") else "(unavailable)"
            return f"program ran without error but the task was NOT accomplished. Final state: {state}"
        return None

    # -- main entry --------------------------------------------------------------
    def solve(self, instruction: str, make_env: Callable[[], RobotAPI],
              success_fn: Callable[[RobotAPI], bool] | None = None,
              max_attempts: int = 3, commit_tools: bool = True, log: Callable[[str], None] = print) -> Result:
        """`make_env` must return a fresh environment (each retry starts from the initial scene).

        With a real robot, run `solve` against a simulator first and replay the final program
        on hardware, since a failed attempt leaves the world partially changed."""
        env = make_env()
        messages = [{"role": "user", "content": self._user_prompt(env, instruction)}]
        result = Result(success=False)

        for i in range(1, max_attempts + 1):
            data, reply = self._ask(messages)
            attempt = Attempt(
                plan=data["plan"],
                new_tools=[ComposedTool(created_for=instruction, **t) for t in data["new_tools"]],
                program=data["program"],
            )
            log(f"\n=== attempt {i} ===\nPLAN:\n{attempt.plan}")
            for t in attempt.new_tools:
                log(f"\nNEW TOOL {t.name}:\n{t.code}")
            log(f"\nPROGRAM:\n{attempt.program}\n\nEXECUTING:")

            env = env if i == 1 else make_env()
            attempt.error = self._try(env, attempt, success_fn)
            result.attempts.append(attempt)
            result.env = env

            if attempt.error is None:
                result.success = True
                log("\n-> success")
                if commit_tools:
                    for t in attempt.new_tools:
                        self.library.add(t)
                    if attempt.new_tools:
                        log(f"-> saved tools to library: {[t.name for t in attempt.new_tools]}")
                return result

            log(f"\n-> failed: {attempt.error}")
            messages.append(reply)
            messages.append({"role": "user", "content":
                             f"That attempt failed.\n{attempt.error}\n"
                             f"The robot has been reset to the initial scene. Return a corrected full response."})
        return result
