"""Planner-side proxy for a LIBERO scene served by cap/libero_server.py.

The server runs in the `liberox` conda env (LIBERO + robosuite 1.4); this module runs in the
planner's env (py3.12 + Anthropic SDK). Primitive names, signatures and docstrings come from the
server, so adding a @primitive there is all it takes to expose it to the LLM.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from multiprocessing.connection import Client
from pathlib import Path

from .primitives import Pose, PrimitiveError, RobotAPI

LIBERO_PYTHON = os.environ.get("LIBERO_PYTHON", str(Path.home() / "anaconda3/envs/liberox/bin/python"))
SERVER = Path(__file__).with_name("libero_server.py")
AUTHKEY = b"cap-libero"


class EpisodeOver(BaseException):
    """Experiment harness: the episode ended (step budget, task success or wall-clock deadline). A BaseException
    so that `except Exception` / `except PrimitiveError` in generated programs does not swallow it."""


def _to_wire(x):
    if isinstance(x, Pose):
        return {"__pose__": [x.x, x.y, x.z]}
    if isinstance(x, dict):
        return {k: _to_wire(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_wire(v) for v in x]
    if hasattr(x, "item"):  # numpy scalar
        return x.item()
    return x


def _from_wire(x):
    if isinstance(x, dict) and "__pose__" in x:
        return Pose(*x["__pose__"])
    if isinstance(x, dict):
        return {k: _from_wire(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_from_wire(v) for v in x]
    return x


class LiberoRobot(RobotAPI):
    def __init__(self, bddl: str, port: int = 6010, seed: int = 7, init_file: str | None = None,
                 init_index: int = 0, video_dir: str | None = None, verbose: bool = True, timeout: float = 180,
                 on_line=None):
        """on_line(str): optional callback for every line the server prints (e.g. '[libero] move_to(...)')."""
        self.on_line = on_line
        cmd = [LIBERO_PYTHON, str(SERVER), "--bddl", str(bddl), "--port", str(port), "--seed", str(seed),
               "--init-index", str(init_index)]
        if init_file:
            cmd += ["--init-file", str(init_file)]
        if video_dir:
            cmd += ["--video-dir", str(video_dir)]
        if not verbose and on_line is None:
            cmd += ["--quiet"]
        env = dict(os.environ, PYTHONNOUSERSITE="1", MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl")
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        ready = threading.Event()
        noise = ("Gym has been unmaintained", "Please upgrade to Gymnasium", "migration_guide",
                 "No private macro file", "private macro file", "setup_macros.py")

        def pump():
            for line in self.proc.stdout:
                if "[libero_server] ready" in line:
                    ready.set()
                if self.on_line is not None and not any(n in line for n in noise):
                    self.on_line(line.rstrip("\n"))
                if verbose and not any(n in line for n in noise):
                    sys.stdout.write(line)
                    sys.stdout.flush()
        threading.Thread(target=pump, daemon=True).start()
        t0 = time.time()
        while not ready.wait(0.5):
            if self.proc.poll() is not None:
                raise RuntimeError(f"LIBERO server exited with code {self.proc.returncode}: {' '.join(cmd)}")
            if time.time() - t0 > timeout:
                self.proc.kill()
                raise RuntimeError("LIBERO server did not start in time")
        self.conn = Client(("127.0.0.1", port), authkey=AUTHKEY)
        self._call("reset", record=False)  # fixes the initial scene that every later reset() restores
        self._spec = self._call("describe")
        self._prims = {name: self._make(name, spec) for name, spec in self._spec.items()}
        self.language = self._call("language")

    # -- RPC ----------------------------------------------------------------------
    deadline: float | None = None  # experiment harness: wall-clock limit (time.time()) for primitive calls

    def _call(self, name, *args, **kwargs):
        if self.deadline is not None and name in self.__dict__.get("_prims", {}) and time.time() > self.deadline:
            raise EpisodeOver("wall_clock")
        self.conn.send_bytes(json.dumps({"name": name, "args": _to_wire(list(args)),
                                         "kwargs": _to_wire(kwargs)}).encode())
        resp = json.loads(self.conn.recv_bytes())
        if "error" in resp:
            if resp["error"] == "PrimitiveError":
                raise PrimitiveError(resp["message"])
            if resp["error"] == "EpisodeOver":
                raise EpisodeOver(resp["message"])
            raise RuntimeError(f"{resp['error']}: {resp['message']}")
        return _from_wire(resp["ok"])

    def _make(self, name, spec):
        def fn(*args, **kwargs):
            return self._call(name, *args, **kwargs)
        fn.__name__ = name
        fn.__doc__ = spec["doc"]
        return fn

    # -- RobotAPI -----------------------------------------------------------------
    def primitives(self) -> dict:
        return dict(self._prims)

    def describe_primitives(self) -> str:
        return "\n\n".join(f"def {n}{s['signature']}:\n    \"\"\"{s['doc']}\"\"\"" for n, s in sorted(self._spec.items()))

    def scene_description(self, positions: bool = True) -> str:
        """positions=False: names and open/closed states only, no ground-truth positions (pair with scene_image)."""
        return self._call("scene", positions=positions)

    def scene_image(self, scale: float = 1.0, path: str | None = None) -> dict:
        """The initial scene (as of the last reset): third-person | wrist view as one PNG (base64 in 'png')."""
        return self._call("scene_image", scale=scale, path=path)

    def state(self) -> dict:
        return self._call("state")

    def reset(self, record: bool = True) -> "LiberoRobot":
        """Restore the initial scene; with record=True also starts a new video file (if recording)."""
        self._call("reset", record=record)
        return self

    def keyframes(self, max_frames: int = 8, scale: float = 1.0, path: str | None = None) -> dict | None:
        """Captioned keyframes of the program run since the last reset, tiled into one PNG (base64 in 'png').
        Saved as episode_NNN_keyframes.png next to the video unless `path` is given."""
        return self._call("keyframes", max_frames=max_frames, scale=scale, path=path)

    def close_video(self) -> str | None:
        return self._call("close_video")

    def close(self):
        try:
            self._call("shutdown")
        except Exception:  # noqa: BLE001
            pass
        self.conn.close()
        self.proc.wait(timeout=30)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
