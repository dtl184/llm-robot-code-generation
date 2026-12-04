"""Web GUI: prompt Claude for a program over the robot primitives, edit it, run it in LIBERO, watch the video.

    cd ~/code_as_policies && .venv/bin/python gui/app.py          # then open http://127.0.0.1:7860

Runs one LIBERO scene at a time (a cap/libero_server.py subprocess in the liberox env) and one job at a
time (load / generate / run); the page polls /api/status for progress. Bound to 127.0.0.1 only.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))

import anthropic  # noqa: E402
import openai  # noqa: E402
from flask import Flask, abort, jsonify, render_template, request, send_file  # noqa: E402

from cap.library import ComposedTool, ToolLibrary  # noqa: E402
from cap.llm import LLMError, load_config, make_llm  # noqa: E402
from cap.planner import MODEL, Attempt, Planner  # noqa: E402

LIBERO_X_ROOT = Path(os.environ.get("LIBERO_X_ROOT", Path.home() / "libero_x_eval/LIBERO-X"))
VIDEO_ROOT = ROOT / "video_rollouts" / "gui"
LIBRARY_DIR = ROOT / "tool_library_libero"
SIM_PORT = int(os.environ.get("CAP_SIM_PORT", 6010))

app = Flask(__name__, template_folder=str(Path(__file__).with_name("templates")))
app.config["TEMPLATES_AUTO_RELOAD"] = True


# ----------------------------------------------------------------------------- tasks
def list_tasks() -> list[dict]:
    groups = [("custom (libero_tasks/)", ROOT / "libero_tasks")]
    for suite in ("libero_10", "libero_90", "libero_goal", "libero_object", "libero_spatial"):
        groups.append((suite, LIBERO_X_ROOT / "libero/libero/bddl_files" / suite))
    for level in sorted(glob.glob(str(LIBERO_X_ROOT / "libero/libero_x/bddl/LEVEL*"))):
        groups.append((f"libero_x {Path(level).name}", Path(level)))
    out = []
    for group, d in groups:
        for f in sorted(d.glob("*.bddl")):
            out.append({"group": group, "name": f.stem, "path": str(f)})
    return out


# ----------------------------------------------------------------------------- session state
class Session:
    def __init__(self):
        self.lock = threading.Lock()
        self.robot = None
        self.bddl = None
        self.scene = ""
        self.language = ""
        self.api_key = None          # only ever held in memory
        self.key_rejected = False
        self.messages: list = []     # Claude conversation for the current instruction
        self.attempt: Attempt | None = None
        self.last_run: dict | None = None
        self._llms = {}
        self.job = {"id": 0, "kind": None, "state": "idle", "log": [], "error": None, "started": None}

    # -- job plumbing -----------------------------------------------------------
    def busy(self):
        return self.job["state"] == "running"

    def start(self, kind, fn):
        with self.lock:
            if self.busy():
                return False
            self.job = {"id": self.job["id"] + 1, "kind": kind, "state": "running", "log": [], "error": None,
                        "started": time.time()}
        threading.Thread(target=self._wrap, args=(fn,), daemon=True).start()
        return True

    def _wrap(self, fn):
        try:
            fn()
            self.job["state"] = "done"
        except anthropic.AuthenticationError:
            self.key_rejected = True
            self.job["error"] = ("Claude API rejected the API key (401). Paste a valid key under 'API key' "
                                 "in the left panel.")
            self.job["state"] = "error"
        except anthropic.APIError as e:
            self.job["error"] = f"Claude API error: {getattr(e, 'status_code', '')} {e.message}"
            self.job["state"] = "error"
        except LLMError as e:
            self.job["error"] = f"LLM error: {e}"
            self.job["state"] = "error"
        except openai.APIConnectionError as e:
            self.job["error"] = f"cannot reach the Qwen server: {e}"
            self.job["state"] = "error"
        except openai.APIError as e:
            self.job["error"] = f"Qwen server error: {getattr(e, 'status_code', '')} {e.message}"
            self.job["state"] = "error"
        except Exception as e:  # noqa: BLE001 - shown in the GUI
            self.job["error"] = f"{type(e).__name__}: {e}"
            self.job["log"].append(traceback.format_exc(limit=3))
            self.job["state"] = "error"

    def log(self, line):
        self.job["log"].append(line)

    # -- LIBERO ---------------------------------------------------------------------
    def load(self, bddl):
        from cap.libero_robot import LiberoRobot

        if self.robot is not None:
            self.log("stopping previous simulator ...")
            try:
                self.robot.close()
            except Exception:  # noqa: BLE001
                pass
            self.robot = None
        self.log(f"starting LIBERO for {Path(bddl).name} (takes ~20 s) ...")
        video_dir = VIDEO_ROOT / Path(bddl).stem
        self.robot = LiberoRobot(bddl, port=SIM_PORT, video_dir=str(video_dir), verbose=False, on_line=self.log)
        self.bddl, self.language = bddl, self.robot.language
        self.scene = self.robot.scene_description()
        self.messages, self.attempt, self.last_run = [], None, None
        self.log("ready")

    # -- LLM ------------------------------------------------------------------------
    def planner(self, opts):
        backend = opts.get("backend") or DEFAULT_BACKEND
        if backend == "claude":
            llm = make_llm("claude", effort=opts.get("effort", "medium"), claude_api_key=self.api_key)
        else:
            key = ("qwen", bool(opts.get("thinking")))
            if key not in self._llms:  # reuse: creating one queries the server for its model
                self._llms[key] = make_llm("qwen", thinking=key[1])
            llm = self._llms[key]
        return Planner(ToolLibrary(LIBRARY_DIR), llm=llm)

    def _ask(self, planner):
        self.log(f"asking {planner.llm.label} ...")
        t0 = time.time()
        data, reply = planner._ask(self.messages)
        if planner.llm.name == "claude":
            self.key_rejected = False
        self.messages.append(reply)
        usage = getattr(planner.llm, "last_usage", None)
        if usage:
            self.log(f"tokens: {usage['prompt']} prompt + {usage['completion']} answer")
        self.attempt = Attempt(plan=data["plan"], program=data["program"],
                               new_tools=[ComposedTool(created_for=self.instruction, **t) for t in data["new_tools"]])
        self.log(f"got a program with {len(self.attempt.new_tools)} new tool(s) in {time.time() - t0:.0f} s")

    def generate(self, instruction, opts):
        self.instruction = instruction
        planner = self.planner(opts)
        self.messages = [{"role": "user", "content": planner._user_prompt(self.robot, instruction)}]
        self.last_run = None
        self._ask(planner)

    def fix(self, opts, note):
        run = self.last_run
        ran_tools = "\n\n".join(t["code"] for t in run["tools"]) or "(none)"
        msg = (f"I ran the following (it may include my edits to your response).\n\nNEW TOOLS:\n{ran_tools}\n\n"
               f"PROGRAM:\n{run['program']}\n\nIt failed:\n{run['error']}\n\n")
        if note:
            msg += f"Note from the operator: {note}\n\n"
        msg += "The robot has been reset to the initial scene. Return a corrected full response."
        self.messages.append({"role": "user", "content": msg})
        self.last_run = None
        self._ask(self.planner(opts))

    def clear(self):
        """Forget the conversation, program and last run, and put the scene back to its initial state."""
        self.messages, self.attempt, self.last_run = [], None, None
        self.instruction = ""
        if self.robot is not None:
            self.log("resetting the scene ...")
            self.robot.reset(record=False)
        self.log("cleared: ready for a new prompt")

    # -- execution --------------------------------------------------------------------
    def run(self, program, tools):
        attempt = Attempt(plan=self.attempt.plan if self.attempt else "", program=program,
                          new_tools=[ComposedTool(t["name"], t["code"], t.get("description", ""),
                                                  getattr(self, "instruction", "")) for t in tools])
        self.log("resetting the scene ...")
        self.robot.reset()
        planner = Planner(ToolLibrary(LIBRARY_DIR), client=object())
        t0 = time.time()
        error = planner._try(self.robot, attempt, lambda env: env.state()["success"])
        state = self.robot.state()
        video = self.robot.close_video()
        self.last_run = {"program": program, "tools": tools, "error": error, "state": state,
                         "video": video, "seconds": round(time.time() - t0, 1), "sim_steps": state.get("steps")}
        self.log("SUCCESS" if error is None else f"FAILED:\n{error}")


S = Session()
_CFG = load_config()
_QWEN = _CFG["qwen"]
DEFAULT_BACKEND = _CFG["default"]


# ----------------------------------------------------------------------------- routes
@app.get("/")
def index():
    return render_template("index.html", model=MODEL, qwen_model=_QWEN.get("model") or "Qwen",
                           default_backend=DEFAULT_BACKEND)


@app.get("/api/tasks")
def api_tasks():
    return jsonify(list_tasks())


@app.get("/api/status")
def api_status():
    since = int(request.args.get("since", 0))
    a = S.attempt
    if a is None and S.last_run is not None:  # e.g. the example program: show what last ran
        a = Attempt(plan="", program=S.last_run["program"],
                    new_tools=[ComposedTool(t["name"], t["code"], t.get("description", ""), "")
                               for t in S.last_run["tools"]])
    return jsonify({
        "job": {**{k: v for k, v in S.job.items() if k != "log"}, "log": S.job["log"][since:],
                "log_len": len(S.job["log"])},
        "loaded": S.robot is not None, "bddl": S.bddl, "language": S.language, "scene": S.scene,
        "default_backend": DEFAULT_BACKEND,
        "has_key": bool(S.api_key or os.environ.get("ANTHROPIC_API_KEY")), "key_rejected": S.key_rejected,
        "key_source": "pasted in GUI" if S.api_key else ("ANTHROPIC_API_KEY" if os.environ.get("ANTHROPIC_API_KEY") else None),
        "attempt": None if a is None else {"plan": a.plan, "program": a.program,
                                           "tools": [{"name": t.name, "description": t.description, "code": t.code}
                                                     for t in a.new_tools]},
        "turns": sum(1 for m in S.messages if m["role"] == "assistant"),
        "last_run": None if S.last_run is None else {
            **{k: v for k, v in S.last_run.items() if k not in ("tools", "program")},
            "video": None if not S.last_run.get("video") else
            "/video/" + str(Path(S.last_run["video"]).relative_to(VIDEO_ROOT))},
    })


def _opts(j):
    return {"backend": j.get("backend") or DEFAULT_BACKEND, "effort": j.get("effort", "medium"),
            "thinking": bool(j.get("thinking", False))}


def _busy():
    return jsonify({"error": "another job is still running"}), 409


@app.post("/api/load")
def api_load():
    bddl = request.json["bddl"]
    if bddl not in {t["path"] for t in list_tasks()}:
        abort(400)
    return jsonify(ok=True) if S.start("load", lambda: S.load(bddl)) else _busy()


@app.post("/api/clear")
def api_clear():
    return jsonify(ok=True) if S.start("clear", S.clear) else _busy()


@app.post("/api/key")
def api_key():
    key = (request.json or {}).get("api_key", "").strip()
    S.api_key = key or None
    S.key_rejected = False
    return jsonify(ok=True)


@app.post("/api/generate")
def api_generate():
    if S.robot is None:
        return jsonify({"error": "load a task first"}), 400
    j = request.json
    instr = j.get("instruction", "").strip() or S.language
    return jsonify(ok=True) if S.start("generate", lambda: S.generate(instr, _opts(j))) else _busy()


@app.post("/api/fix")
def api_fix():
    if S.last_run is None or S.last_run["error"] is None or not S.messages:
        return jsonify({"error": "nothing to fix: generate and run a program first"}), 400
    j = request.json
    return jsonify(ok=True) if S.start("fix", lambda: S.fix(_opts(j), j.get("note", "").strip())) \
        else _busy()


@app.post("/api/run")
def api_run():
    if S.robot is None:
        return jsonify({"error": "load a task first"}), 400
    j = request.json
    return jsonify(ok=True) if S.start("run", lambda: S.run(j["program"], j.get("tools", []))) else _busy()


@app.get("/api/library")
def api_library():
    lib = ToolLibrary(LIBRARY_DIR)
    return jsonify([{"name": t.name, "description": t.description, "code": t.code, "created_for": t.created_for}
                    for t in lib.tools.values()])


@app.post("/api/library/save")
def api_library_save():
    lib = ToolLibrary(LIBRARY_DIR)
    names = []
    for t in request.json.get("tools", []):
        lib.add(ComposedTool(t["name"], t["code"], t.get("description", ""), getattr(S, "instruction", "gui")))
        names.append(t["name"])
    return jsonify(saved=names)


@app.post("/api/library/delete")
def api_library_delete():
    ToolLibrary(LIBRARY_DIR).remove(request.json["name"])
    return jsonify(ok=True)


@app.post("/api/library/seed")
def api_library_seed():
    """Add the hand-verified reference tools from examples/ (pick, push_into, swing_door, ...)."""
    from ref_mug_microwave import TOOLS
    from ref_open_microwave import OPEN_TOOL, PLACE_TOOL

    lib = ToolLibrary(LIBRARY_DIR)
    for t in [*TOOLS, OPEN_TOOL, PLACE_TOOL]:
        lib.add(t)
    return jsonify(saved=[t.name for t in [*TOOLS, OPEN_TOOL, PLACE_TOOL]])


@app.get("/api/example")
def api_example():
    """A known-good program for the closed-microwave task, to try Run without calling Claude."""
    import ref_open_microwave as ref
    from ref_mug_microwave import TOOLS

    return jsonify({"bddl": str(ref.BDDL), "plan": "hand-written reference (examples/ref_open_microwave.py)",
                    "program": ref.PROGRAM.strip() + "\n",
                    "tools": [{"name": t.name, "description": t.description, "code": t.code}
                              for t in [*TOOLS, ref.OPEN_TOOL, ref.PLACE_TOOL]]})


@app.get("/video/<path:rel>")
def video(rel):
    p = (VIDEO_ROOT / rel).resolve()
    if VIDEO_ROOT.resolve() not in p.parents or not p.is_file():
        abort(404)
    return send_file(p, mimetype="video/mp4", conditional=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    VIDEO_ROOT.mkdir(parents=True, exist_ok=True)
    import signal

    def _stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _stop)
    print(f"Code-as-Policies GUI on http://127.0.0.1:{a.port}", flush=True)
    try:
        app.run(host="127.0.0.1", port=a.port, threaded=True, debug=False)
    finally:
        if S.robot is not None:
            S.robot.close()
