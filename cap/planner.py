"""LLM program synthesis: prompt -> (new composed tools + program) -> execute -> repair."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable

from . import executor
from .library import ComposedTool, ToolLibrary
from .llm import CLAUDE_MODEL as MODEL, ClaudeLLM, image_part
from .primitives import RobotAPI

SYSTEM = """You write Python robot programs by composing a fixed set of primitive actions.

You are given:
- PRIMITIVES: the only low-level robot functions that exist.
- TOOL LIBRARY: higher-level functions previously composed from primitives. Reuse them.
- A scene description and a natural-language instruction. The scene may come as an image instead of
  coordinates: then find positions at run time with the perception primitives (get_pose, get_bbox, ...).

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
and the robot is reset to the initial scene; return a corrected response.

In a corrected or revised response, new_tools lists only the tools you add or change: tools from the
previous version that you leave out are kept as they were. Always return the full program."""

KEEP_NOTE = ("Return the full program; in new_tools include only tools you add or change "
             "(tools you leave out are kept as they were).")


GOAL_NOT_MET = "program ran without error but the task was NOT accomplished"

JUDGE_SYSTEM = """You review a robot run. A program composed from robot primitives was executed in a physics
simulator to carry out an instruction. You get the instruction, the code that ran, the outcome (errors and the
simulator's automatic goal check) and usually an image of keyframes of the run.

Decide whether the run SATISFIES THE INSTRUCTION as a careful human operator would judge it:
- Every part of the instruction must have happened (right objects, right places, right order, any requested
  manner such as "gently" or "lift high").
- If the program raised an error, or the automatic goal check failed for the task's own instruction, it is not
  satisfied.
- Do not invent requirements the instruction does not state. Do not reject a run only because it could be faster.
- Base your judgement on evidence (outcome text, goal check, keyframes). If the evidence is inconclusive about a
  stated requirement, it is not satisfied.

Respond with:
- satisfied: true or false.
- reason: one or two sentences citing the evidence.
- feedback: if not satisfied, concrete instructions for the programmer on what to change (what went wrong
  physically and how to fix it); empty if satisfied."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"satisfied": {"type": "boolean"}, "reason": {"type": "string"}, "feedback": {"type": "string"}},
    "required": ["satisfied", "reason", "feedback"],
    "additionalProperties": False,
}


def merge_tools(previous: list, new: list) -> list:
    """Tools of a revised response: the new/changed ones, plus earlier ones it did not redefine."""
    names = {t.name for t in new}
    return list(new) + [t for t in previous if t.name not in names]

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

    def __init__(self, library: ToolLibrary, client=None, model: str = MODEL, effort: str = "medium", llm=None,
                 vision: bool = True, max_frames: int = 8, scene_image: bool = False):
        """vision: attach captioned keyframes of a failed run (if the robot records them) to the feedback.
        scene_image: describe the scene to the model with an image of it plus a text without ground-truth
        positions (needs a robot with scene_image(), e.g. LiberoRobot), instead of a text with coordinates."""
        self.library = library
        self.vision, self.max_frames = vision, max_frames
        self.scene_image = scene_image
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

    def judge(self, instruction: str, program: str, tools: list, outcome: str, frames: dict | None) -> dict:
        """Ask the LLM (as a reviewer, in a fresh conversation) whether a run satisfied the instruction.
        Returns {"satisfied": bool, "reason": str, "feedback": str}."""
        code = "\n\n".join(t["code"] for t in tools) or "(none)"
        text = (f"INSTRUCTION: {instruction}\n\nTOOLS DEFINED FOR THIS RUN:\n{code}\n\nPROGRAM:\n{program}\n\n"
                f"OUTCOME:\n{outcome}\n\nDid this run satisfy the instruction?")
        data, _ = self.llm.ask(JUDGE_SYSTEM, [{"role": "user", "content": self.feedback(text, frames)}],
                               JUDGE_SCHEMA)
        return {"satisfied": bool(data["satisfied"]), "reason": str(data.get("reason", "")).strip(),
                "feedback": str(data.get("feedback", "")).strip()}

    def _uses_image(self, env: RobotAPI) -> bool:
        return self.scene_image and hasattr(env, "scene_image")

    def _user_prompt(self, env: RobotAPI, instruction: str, scene: str | None = None) -> str:
        """scene: the scene text to use (default: env's current one)."""
        if scene is None:
            scene = env.scene_description(positions=False) if self._uses_image(env) else env.scene_description()
        return (
            f"PRIMITIVES:\n{env.describe_primitives()}\n\n"
            f"Also available: class Pose(x, y, z) (a 3-vector: supports p + q, p - q, p * k, -p, p[i], "
            f"x, y, z = p, .x/.y/.z, .offset(dx=0, dy=0, dz=0), .dist(other), .norm()); "
            f"`math` (sin, cos, atan2, pi, ...); exception PrimitiveError.\n\n"
            f"TOOL LIBRARY:\n{self.library.describe()}\n\n"
            f"SCENE: {scene}\n\n"
            f"INSTRUCTION: {instruction}"
        )

    def user_message(self, env: RobotAPI, instruction: str, image: dict | None = None, scene: str | None = None):
        """Content of the first user message: the prompt text, plus an image of the scene if scene_image is on.
        `image`, `scene`: a scene_image() result and scene text to reuse (default: fetched from env)."""
        text = self._user_prompt(env, instruction, scene)
        if not self._uses_image(env):
            return text
        image = image or env.scene_image()
        small = env.scene_image(scale=0.6)
        intro = ("The attached image shows the scene as it is now, before the program runs: the third-person "
                 "camera (left half: looking back at the robot from across the table; the robot is at the top, "
                 "world +x points down the image and +y to the image's left) and the wrist camera (right half). "
                 "No coordinates are given: use the image to understand the layout, and get positions in the "
                 "program with get_pose / get_bbox / get_region / get_handle_pose.\n\n")
        return [{"type": "text", "text": intro + text},
                image_part(image["png"], image["width"], image["height"], "image of the scene",
                           [{k: small[k] for k in ("png", "width", "height")}])]

    def keyframes(self, env: RobotAPI) -> dict | None:
        """Keyframes of the run just executed on `env` (None if disabled or unsupported)."""
        if not self.vision or not hasattr(env, "keyframes"):
            return None
        full = env.keyframes(max_frames=self.max_frames)
        if full:  # a smaller copy (~1/3 of the tokens) for when the context is tight; not saved to disk
            small = env.keyframes(max_frames=self.max_frames, scale=0.6, path="")
            full["smaller"] = [{k: small[k] for k in ("png", "width", "height")}] if small else []
        return full

    @staticmethod
    def feedback(text: str, frames: dict | None):
        """User-message content for failure feedback: plain text, or text + the keyframe image."""
        if not frames:
            return text
        intro = (f"The attached image shows {len(frames['captions'])} of the {frames['total']} keyframes of the "
                 f"run, in order, each taken right after the primitive call in its caption (number = call index; "
                 f"0 = the initial scene). Each tile is the third-person camera (left half: looking back at the robot "
                 f"from across the table; the robot is at the top, world +x points down the image and +y to the "
                 f"image's left) and the wrist camera (right half). A red caption marks a call that failed. Use it "
                 f"to see what physically happened (missed grasp, collision, object knocked over, door still "
                 f"closed, ...).\n\n")
        return [{"type": "text", "text": intro + text},
                image_part(frames["png"], frames["width"], frames["height"], "keyframes of the run",
                           frames.get("smaller"))]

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
            return f"{GOAL_NOT_MET}. Final state: {state}"
        return None

    # -- main entry --------------------------------------------------------------
    def solve(self, instruction: str, make_env: Callable[[], RobotAPI],
              success_fn: Callable[[RobotAPI], bool] | None = None,
              max_attempts: int = 3, commit_tools: bool = True, log: Callable[[str], None] = print) -> Result:
        """`make_env` must return a fresh environment (each retry starts from the initial scene).

        With a real robot, run `solve` against a simulator first and replay the final program
        on hardware, since a failed attempt leaves the world partially changed."""
        env = make_env()
        messages = [{"role": "user", "content": self.user_message(env, instruction)}]
        result = Result(success=False)

        for i in range(1, max_attempts + 1):
            data, reply = self._ask(messages)
            if getattr(self.llm, "last_note", None):
                log(f"[llm] {self.llm.last_note}")
            if getattr(self.llm, "last_usage", None):
                log(f"[llm] tokens: {self.llm.last_usage['prompt']} prompt + {self.llm.last_usage['completion']} answer")
            attempt = Attempt(
                plan=data["plan"],
                new_tools=[ComposedTool(created_for=instruction, **t) for t in data["new_tools"]],
                program=data["program"],
            )
            if result.attempts:  # a revision lists only changed tools: keep the rest of the previous version
                kept = [t.name for t in result.attempts[-1].new_tools if t.name not in {x.name for x in attempt.new_tools}]
                attempt.new_tools = merge_tools(result.attempts[-1].new_tools, attempt.new_tools)
                if kept:
                    log(f"(kept unchanged from the previous attempt: {', '.join(kept)})")
            log(f"\n=== attempt {i} ===\nPLAN:\n{attempt.plan}")
            for t in attempt.new_tools:
                log(f"\nNEW TOOL {t.name}:\n{t.code}")
            log(f"\nPROGRAM:\n{attempt.program}\n\nEXECUTING:")

            env = env if i == 1 else make_env()
            attempt.error = self._try(env, attempt, success_fn)
            frames = self.keyframes(env) if attempt.error is not None and i < max_attempts else None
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
            if frames:
                log(f"-> sending {len(frames['captions'])} keyframes to the model"
                    + (f" (saved to {frames['path']})" if frames.get("path") else ""))
            messages.append(reply)
            messages.append({"role": "user", "content": self.feedback(
                f"That attempt failed.\n{attempt.error}\n"
                f"The robot has been reset to the initial scene. Return a corrected response. {KEEP_NOTE}", frames)})
        return result
