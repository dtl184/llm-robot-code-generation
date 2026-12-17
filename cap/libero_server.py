"""LIBERO primitive server. Runs in the `liberox` conda env (py3.9, robosuite 1.4, MuJoCo 2.3).

    PYTHONNOUSERSITE=1 ~/anaconda3/envs/liberox/bin/python -m cap.libero_server --port 6010

The planner (py3.12, Anthropic SDK) talks to it over a local socket with JSON messages
(see cap/libero_robot.py), so the two interpreters never share a process. Every robot
motion is produced by env.step() with LIBERO's OSC_POSE delta actions, never by
writing simulator state.

Action convention (robosuite osc_pose.json, as used by LIBERO):
  a[0:3] position delta x 0.05 m, world frame;  a[3:6] axis-angle delta x 0.5 rad, world frame
  a[6] gripper: -1 open, +1 close.  20 Hz control.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
import subprocess
import sys
import traceback
from multiprocessing.connection import Listener
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np  # noqa: E402

OSC_POS_SCALE = 0.05
OSC_ROT_SCALE = 0.5
CAM_RES = 256
# Primitives that move the robot: a keyframe is taken after each call (queries change nothing).
MOTION_PRIMS = {"move_to", "move_by", "go_home", "open_gripper", "close_gripper", "grasp", "grasp_handle"}
EVENT_PRIMS = {"grasp", "grasp_handle", "open_gripper", "close_gripper", "go_home"}
MAX_KEYFRAMES = 400


def _fmt_call(name, args, kwargs):
    def f(v):
        if isinstance(v, np.ndarray):
            return "(" + ", ".join(f"{x:.2f}" for x in v.ravel()) + ")"
        if isinstance(v, float):
            return f"{v:.2f}"
        return repr(v)
    parts = [f(a) for a in args] + [f"{k}={f(v)}" for k, v in kwargs.items()]
    return f"{name}({', '.join(parts)})"
AUTHKEY = b"cap-libero"
GEOM_BOX, GEOM_SPHERE, GEOM_CAPSULE, GEOM_ELLIPSOID, GEOM_CYLINDER, GEOM_MESH = 6, 2, 3, 4, 5, 7
JNT_SLIDE, JNT_HINGE = 2, 3


class PrimitiveError(RuntimeError):
    pass


class EpisodeOver(BaseException):
    """Experiment harness only (see configure()): the episode's step budget is used up or the task's success
    predicate holds. A BaseException so that `except Exception` in generated code cannot swallow it."""


def primitive(fn):
    fn.__is_primitive__ = True
    return fn


# -- small rotation helpers (world frame) ---------------------------------------
def _rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _rot_err(R_goal, R_cur):
    """World-frame axis-angle w with exp(w) @ R_cur = R_goal."""
    from robosuite.utils import transform_utils as T

    q = T.mat2quat(R_goal @ R_cur.T)
    if q[3] < 0:
        q = -q
    return T.quat2axisangle(q)


# Top-down grasp, matching the Panda's home orientation in LIBERO: approach axis (local +z) = world -z,
# fingers separated along world y.
R_TOP_DOWN = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])


def gripper_rotation(yaw: float, tilt: float) -> np.ndarray:
    """Approach direction = (cos(yaw) sin(tilt), sin(yaw) sin(tilt), -cos(tilt))."""
    return _rz(yaw) @ _ry(-tilt) @ R_TOP_DOWN


class LiberoPrimitives:
    """Owns one LIBERO env. Public methods marked @primitive are what the LLM may call."""

    def __init__(self, bddl: str, seed: int = 7, init_file: str | None = None, init_index: int = 0,
                 video_dir: str | None = None, verbose: bool = True):
        from libero.libero.envs import OffScreenRenderEnv

        self.bddl, self.seed, self.init_file, self.init_index = bddl, seed, init_file, init_index
        self.video_dir = Path(video_dir) if video_dir else None
        self.verbose = verbose
        self.env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=CAM_RES, camera_widths=CAM_RES,
                                      horizon=100000, ignore_done=True)
        self.inner = self.env.env
        self.language = self.inner.parsed_problem.get("language_instruction") or ""
        if isinstance(self.language, list):
            self.language = " ".join(self.language)
        self._video = None
        self._episode = 0
        self._init_state = None
        # Experiment-harness episode mode (off by default; set through configure()).
        self.max_steps, self.stop_on_success, self.track_signals = None, False, False
        self.done_reason, self.signals, self._settling, self.settle_steps = None, None, False, 10
        self.reset(record=False, snapshot=False)

    def configure(self, init_index: int | None = None, max_steps: int | None = None,
                  stop_on_success: bool | None = None, track_signals: bool | None = None) -> dict:
        """Experiment harness: choose the official init state and the episode rules for the next reset()."""
        if init_index is not None:
            self.init_index = int(init_index)
        if max_steps is not None:
            self.max_steps = int(max_steps) if max_steps > 0 else None
        if stop_on_success is not None:
            self.stop_on_success = bool(stop_on_success)
        if track_signals is not None:
            self.track_signals = bool(track_signals)
        return {"init_index": self.init_index, "max_steps": self.max_steps, "stop_on_success": self.stop_on_success}

    def episode_info(self) -> dict:
        """Experiment harness: environment-side record of the current episode."""
        return {"policy_steps": self.steps - self.settle_steps, "done_reason": self.done_reason,
                "success": bool(self.inner._check_success()),
                "signals": self.signals.summary() if self.signals is not None else None,
                "sim_state_after_settle": getattr(self, "_state_after_settle", None)}

    # ------------------------------------------------------------------ lifecycle
    def reset(self, record: bool = True, snapshot: bool = True, video_path: str | None = None) -> dict:
        """Restore the exact initial scene (same seed / init state every time); starts a new video episode."""
        self.close_video()
        self.done_reason, self.signals = None, None
        self.env.seed(self.seed)
        self.obs = self.env.reset()
        if self.init_file:
            import torch

            states = torch.load(self.init_file)
            s = states[self.init_index]
            self.obs = self.env.set_init_state(s.numpy() if hasattr(s, "numpy") else np.asarray(s))
        else:
            # Seeding alone does not reproduce LIBERO's object placement across resets of one env (it depends on
            # state left by the previous episode), so restore the full sim state captured at the first reset.
            # (The snapshot is the scene of the first reset after start-up: the one the reference programs and
            # tests were verified on.)
            if self._init_state is None:
                if snapshot:
                    self._init_state = self.inner.sim.get_state().flatten().copy()
            else:
                self.obs = self.env.set_init_state(self._init_state)
        # let objects settle with the gripper open
        self.sim = self.inner.sim
        self.model = self.sim.model
        self.robot = self.inner.robots[0]
        self.site = self.robot.eef_site_id
        self.grip_cmd = -1.0
        self.steps = 0
        p, _ = self._eef()
        self._target = (p.copy(), gripper_rotation(0.0, 0.0))
        self._settling = True
        for _ in range(self.settle_steps):
            self._step(np.r_[np.zeros(6), -1.0])
        self._settling = False
        self._state_after_settle = [round(float(v), 6) for v in self.sim.get_state().flatten()[:64]]
        if self.track_signals:
            from episode_signals import EpisodeSignals

            self.signals = EpisodeSignals(self.inner)
        self._q_home = self._arm_q()
        self._p_home = self._eef()[0]
        self.log = []
        self.keyframes = []
        self._add_keyframe("start")
        self._scene_frame = self.keyframes[0]["img"]  # the initial scene, for scene_image()
        if video_path and record:
            Path(video_path).parent.mkdir(parents=True, exist_ok=True)
            self._video = _H264Writer(Path(video_path), CAM_RES * 2, CAM_RES)
        elif self.video_dir is not None and record:
            self._episode += 1
            self.video_dir.mkdir(parents=True, exist_ok=True)
            self._video = _H264Writer(self.video_dir / f"episode_{self._episode:03d}.mp4", CAM_RES * 2, CAM_RES)
        return {"language": self.language}

    def close_video(self) -> str | None:
        if self._video is None:
            return None
        path = str(self._video.path)
        self._video.close()
        self._video = None
        return path

    # ------------------------------------------------------------------ low level
    def _say(self, msg):
        self.log.append(msg)
        if self.verbose:
            print(f"  [libero] {msg}", flush=True)

    def _eef(self):
        return (np.array(self.sim.data.site_xpos[self.site]),
                np.array(self.sim.data.site_xmat[self.site]).reshape(3, 3))

    def _step(self, a):
        if self.done_reason is not None and not self._settling:
            raise EpisodeOver(self.done_reason)
        self.obs, _, _, _ = self.env.step(np.asarray(a, dtype=np.float64))
        self.steps += 1
        if self._video is not None:
            agent = self.obs["agentview_image"][::-1, ::-1]
            wrist = self.obs["robot0_eye_in_hand_image"][::-1, ::-1]
            self._video.write(np.concatenate([agent, wrist], axis=1))
        if not self._settling and (self.max_steps or self.stop_on_success or self.signals is not None):
            k = self.steps - self.settle_steps
            ok = bool(self.inner._check_success())
            if self.signals is not None:
                self.signals.update(k, ok)
            if self.stop_on_success and ok:
                self.done_reason = "success"
            elif self.max_steps and k >= self.max_steps:
                self.done_reason = "timeout"
            if self.done_reason is not None:
                raise EpisodeOver(self.done_reason)

    # ------------------------------------------------------------------ keyframes (visual feedback for the LLM)
    def _frame(self):
        agent = self.obs["agentview_image"][::-1, ::-1]
        wrist = self.obs["robot0_eye_in_hand_image"][::-1, ::-1]
        return np.ascontiguousarray(np.concatenate([agent, wrist], axis=1))

    def _add_keyframe(self, caption, failed=False):
        """Called after every motion primitive the program invokes (see serve())."""
        self.keyframes.append({"n": len(self.keyframes), "caption": caption, "failed": failed,
                               "event": caption.split("(")[0] in EVENT_PRIMS, "img": self._frame()})
        if len(self.keyframes) > MAX_KEYFRAMES:  # bound memory on long closed-loop programs; keep the start
            del self.keyframes[1]

    def keyframes_image(self, max_frames: int = 8, cols: int = 2, scale: float = 1.0, path: str | None = None):
        """Tile up to `max_frames` captioned keyframes (agent view | wrist view) into one PNG.

        Always keeps the start and the last frames (where a failure shows); fills the rest with gripper events
        (grasp, close/open gripper, ...) and evenly spaced motions. Returns {png (base64), width, height,
        captions, total} or None if nothing was recorded."""
        import base64

        import cv2

        K = self.keyframes
        if not K:
            return None
        if len(K) <= max_frames:
            chosen = list(range(len(K)))
        else:
            tail = list(range(len(K) - min(3, max_frames - 1), len(K)))
            slots = max_frames - 1 - len(tail)
            middle = list(range(1, tail[0]))
            events = [i for i in middle if K[i]["event"]]
            pick = (events if len(events) <= slots else
                    [events[round(j * (len(events) - 1) / max(1, slots - 1))] for j in range(slots)])
            rest = [i for i in middle if i not in pick]
            need = slots - len(set(pick))
            if need > 0 and rest:
                pick += [rest[round(j * (len(rest) - 1) / max(1, need - 1))] for j in range(min(need, len(rest)))]
            chosen = sorted({0, *pick, *tail})
        band = 22
        tiles = []
        for i in chosen:
            k = K[i]
            img = cv2.cvtColor(k["img"], cv2.COLOR_RGB2BGR)
            cap = f"{k['n']}. {k['caption']}" + ("  FAILED" if k["failed"] else "")
            font, fs = cv2.FONT_HERSHEY_SIMPLEX, 0.45
            while cv2.getTextSize(cap, font, fs, 1)[0][0] > img.shape[1] - 8 and len(cap) > 8:
                cap = cap[:-4] + "..."
            head = np.full((band, img.shape[1], 3), (40, 40, 170) if k["failed"] else (50, 50, 50), np.uint8)
            cv2.putText(head, cap, (4, 15), font, fs, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(np.concatenate([head, img], axis=0))
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.concatenate(tiles[r:r + cols], axis=1) for r in range(0, len(tiles), cols)]
        sheet = np.concatenate(rows, axis=0)
        if scale != 1.0:
            sheet = cv2.resize(sheet, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".png", sheet)
        if path is None and self.video_dir is not None and self._episode:
            path = str(self.video_dir / f"episode_{self._episode:03d}_keyframes.png")  # next to the episode video
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_bytes(buf.tobytes())
        return {"png": base64.b64encode(buf.tobytes()).decode(), "width": int(sheet.shape[1]),
                "height": int(sheet.shape[0]), "captions": [K[i]["caption"] for i in chosen], "total": len(K), "path": path}

    def scene_image(self, scale: float = 1.0, path: str | None = None) -> dict:
        """The initial scene (as of the last reset) as one PNG: third-person view | wrist view, the same layout as
        the video and keyframes. Returns {png (base64), width, height, path}."""
        import base64

        import cv2

        img = cv2.cvtColor(self._scene_frame, cv2.COLOR_RGB2BGR)
        if scale != 1.0:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".png", img)
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_bytes(buf.tobytes())
        return {"png": base64.b64encode(buf.tobytes()).decode(), "width": int(img.shape[1]),
                "height": int(img.shape[0]), "path": path}

    def _servo_action(self, target_p, target_R, max_trans=0.6, max_rot=0.3):
        p, R = self._eef()
        tr = (target_p - p) / OSC_POS_SCALE
        n = np.linalg.norm(tr)
        if n > max_trans:
            tr *= max_trans / n
        rot = _rot_err(target_R, R) / OSC_ROT_SCALE
        n = np.linalg.norm(rot)
        if n > max_rot:
            rot *= max_rot / n
        return np.r_[tr, rot, self.grip_cmd]

    def _arm_qadr(self):
        m = self.model
        return [m.jnt_qposadr[m.joint_name2id(j)] for j in self.robot.robot_joints]

    def _arm_q(self):
        return np.array(self.sim.data.qpos[self._arm_qadr()])

    def _fk(self, q_arm):
        """Grip-site pose for arm joints q_arm on a scratch MjData (the live sim is untouched)."""
        import mujoco

        raw = self.model._model
        if getattr(self, "_scratch_model", None) is not raw:
            self._scratch_model, self._scratch = raw, mujoco.MjData(raw)
        d = self._scratch
        d.qpos[:] = self.sim.data.qpos[:]
        d.qpos[self._arm_qadr()] = q_arm
        mujoco.mj_kinematics(raw, d)
        return np.array(d.site_xpos[self.site]), np.array(d.site_xmat[self.site]).reshape(3, 3)

    def _hold(self, steps):
        for _ in range(steps):
            self._step(self._servo_action(*self._target))

    def _body_subtree(self, root_id):
        m = self.model
        ids = [root_id]
        for b in range(m.nbody):
            p = b
            while p != 0 and p != root_id:
                p = m.body_parentid[p]
            if p == root_id and b != root_id:
                ids.append(b)
        return ids

    def _geoms_of_bodies(self, body_ids, collision_only=True):
        m = self.model
        out = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] in body_ids:
                if collision_only and m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
                    continue
                out.append(g)
        return out

    def _geom_aabb(self, g):
        m, d = self.model, self.sim.data
        pos, R = np.array(d.geom_xpos[g]), np.array(d.geom_xmat[g]).reshape(3, 3)
        t, s = m.geom_type[g], np.array(m.geom_size[g])
        if t == GEOM_MESH:
            raw = m._model
            mid = raw.geom_dataid[g]
            a, n = raw.mesh_vertadr[mid], raw.mesh_vertnum[mid]
            v = raw.mesh_vert[a:a + n] @ R.T + pos
            return v.min(0), v.max(0)
        if t == GEOM_BOX:
            half = s
        elif t == GEOM_SPHERE:
            half = np.array([s[0]] * 3)
        elif t in (GEOM_CAPSULE, GEOM_CYLINDER):
            half = np.array([s[0], s[0], s[1] + (s[0] if t == GEOM_CAPSULE else 0)])
        elif t == GEOM_ELLIPSOID:
            half = s
        else:
            half = np.array([m.geom_rbound[g]] * 3)
            return pos - half, pos + half
        ext = np.abs(R) @ half
        return pos - ext, pos + ext

    def _entity_bodies(self, name):
        inner = self.inner
        if name in inner.objects_dict or name in inner.fixtures_dict:
            return self._body_subtree(inner.obj_body_id[name])
        raise PrimitiveError(f"unknown object '{name}'. Known: {self.get_object_names() + self.get_fixture_names()}")

    def _aabb(self, name, exclude_moving=False):
        bodies = self._entity_bodies(name)
        if exclude_moving:
            moving = {self.model.jnt_bodyid[j] for j in self._part_joints_all(name)}
            moving_sub = set()
            for b in moving:
                moving_sub |= set(self._body_subtree(b))
            bodies = [b for b in bodies if b not in moving_sub]
        geoms = self._geoms_of_bodies(bodies) or self._geoms_of_bodies(bodies, collision_only=False)
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for g in geoms:
            a, b = self._geom_aabb(g)
            lo, hi = np.minimum(lo, a), np.maximum(hi, b)
        return lo, hi

    def _part_joints_all(self, fixture):
        """Hinge/slide joints belonging to a fixture."""
        m = self.model
        bodies = set(self._entity_bodies(fixture))
        return [j for j in range(m.njnt) if m.jnt_type[j] in (JNT_SLIDE, JNT_HINGE) and m.jnt_bodyid[j] in bodies]

    def _parts(self):
        """articulated part name -> (owner state name, [joint ids])."""
        m, inner, out = self.model, self.inner, {}
        for name, obj in inner.fixtures_dict.items():
            joints = getattr(obj, "joints", []) or []
            ids = [m.joint_name2id(j) for j in joints if j in [m.joint_id2name(i) for i in range(m.njnt)]]
            ids = [j for j in ids if m.jnt_type[j] in (JNT_SLIDE, JNT_HINGE)]
            if ids:
                out[name] = ids
        for name, site in inner.object_sites_dict.items():
            joints = getattr(site, "joints", None) or []
            ids = [m.joint_name2id(j) for j in joints]
            if ids:
                out[name] = ids
        return out

    def _part(self, part):
        parts = self._parts()
        if part not in parts:
            raise PrimitiveError(f"'{part}' is not an articulated part. Articulated parts: {list(parts)}")
        return parts[part]

    def _contacts(self, prefix):
        sim, hits = self.sim, set()
        for i in range(sim.data.ncon):
            c = sim.data.contact[i]
            n1 = self.model.geom_id2name(c.geom1) or ""
            n2 = self.model.geom_id2name(c.geom2) or ""
            a, b = n1.startswith(prefix), n2.startswith(prefix)
            if a != b:
                hits.add(self._geom_owner(c.geom2 if a else c.geom1))
        return sorted(h for h in hits if h)

    def _contact_report(self):
        """'robot part -> scene part' pairs, e.g. 'hand -> microwave_1 (door)'."""
        sim, m, out = self.sim, self.model, set()
        for i in range(sim.data.ncon):
            c = sim.data.contact[i]
            for gs, go in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                n = m.geom_id2name(gs) or ""
                on = m.geom_id2name(go) or ""
                if not n.startswith(("gripper0_", "robot0_")) or on.startswith(("gripper0_", "robot0_")):
                    continue
                part = ("finger" if "finger" in n else "hand" if n.startswith("gripper0_")
                        else n.replace("robot0_", "arm ").split("_")[0] + " " + n.split("_")[1] if "_" in n else n)
                owner = self._geom_owner(go)
                sub = ""
                for j in range(m.njnt):
                    if m.jnt_type[j] in (JNT_SLIDE, JNT_HINGE) and m.geom_bodyid[go] in self._body_subtree(m.jnt_bodyid[j]):
                        sub = " (door)" if m.jnt_type[j] == JNT_HINGE else " (drawer)"
                        break
                out.add(f"{part} -> {owner}{sub}")
        return sorted(out)

    def _geom_owner(self, g):
        b = self.model.geom_bodyid[g]
        for name in list(self.inner.objects_dict) + list(self.inner.fixtures_dict):
            root = self.inner.obj_body_id[name]
            p = b
            while p != 0:
                if p == root:
                    return name
                p = self.model.body_parentid[p]
        bn = self.model.body_id2name(b) or ""
        return "table" if "table" in bn else bn

    # ------------------------------------------------------------------ perception
    @primitive
    def get_object_names(self) -> list:
        """Names of movable objects in the scene (things that can be picked up)."""
        return list(self.inner.objects_dict)

    @primitive
    def get_fixture_names(self) -> list:
        """Names of fixed furniture/appliances (microwave, cabinet, table, ...)."""
        return [n for n in self.inner.fixtures_dict if "table" not in n] + [n for n in self.inner.fixtures_dict if "table" in n]

    @primitive
    def get_region_names(self) -> list:
        """Names of placement regions, e.g. 'microwave_1_heating_region' (inside the microwave),
        'wooden_cabinet_1_top_region' (inside the top drawer), 'plate_1_contain_region'."""
        return list(self.inner.object_sites_dict)

    @primitive
    def get_articulated_parts(self) -> list:
        """Names of parts that open/close: a fixture with one door (e.g. 'microwave_1') or a drawer
        region (e.g. 'wooden_cabinet_1_top_region'). Use with get_joint / get_handle_pose / is_open."""
        return list(self._parts())

    @primitive
    def get_pose(self, name: str) -> "Pose":
        """Center of an object's/fixture's bounding box, or the center of a region. Use get_bbox for extents."""
        if name in self.inner.object_sites_dict:
            return self.get_region(name)["center"]
        lo, hi = self._aabb(name, exclude_moving=name in self.inner.fixtures_dict)
        return (lo + hi) / 2

    @primitive
    def get_bbox(self, name: str) -> dict:
        """Axis-aligned bounding box of an object or fixture: {'min': Pose, 'max': Pose, 'size': (dx, dy, dz)}.
        For articulated fixtures the moving door/drawers are excluded (body only)."""
        if name in self.inner.object_sites_dict:
            r = self.get_region(name)
            c, h = np.asarray(r["center"]), np.asarray(r["half_size"])
            return {"min": c - h, "max": c + h, "size": tuple(2 * h)}
        lo, hi = self._aabb(name, exclude_moving=name in self.inner.fixtures_dict)
        return {"min": lo, "max": hi, "size": tuple(hi - lo)}

    @primitive
    def get_region(self, name: str) -> dict:
        """A placement region: {'center': Pose, 'half_size': (hx, hy, hz)} as a world-axis box
        (approximate if the region is rotated). Objects placed so their bottom rests inside it count as 'in'/'on' it."""
        if name not in self.inner.object_sites_dict:
            raise PrimitiveError(f"unknown region '{name}'. Regions: {self.get_region_names()}")
        sid = self.model.site_name2id(name)
        R = np.array(self.sim.data.site_xmat[sid]).reshape(3, 3)
        half = np.abs(R) @ np.array(self.model.site_size[sid])
        return {"center": np.array(self.sim.data.site_xpos[sid]), "half_size": tuple(half)}

    @primitive
    def get_joint(self, part: str) -> dict:
        """State of an articulated part: {'type': 'hinge'|'slide', 'value': rad or m, 'range': (lo, hi),
        'is_open': bool, 'is_closed': bool, 'axis': (x, y, z) world direction, 'anchor': Pose on the joint axis,
        'open_direction': (x, y, z), 'open_range': (a, b), 'closed_range': (a, b), 'normal': (x, y, z)}.
        'normal' is the current outward normal of the door/drawer front (the side the handle is on).
        Hinged doors also have 'edge_direction' (unit vector, horizontal, from the hinge axis toward the door's free
        edge), 'width' (hinge axis to free edge, m), 'thickness' (m), 'face_offset' and 'top_z'/'bottom_z' of the
        door panel: the panel's mid-plane at radius r is at anchor + edge_direction * r + normal * face_offset. The part counts as open when
        its value is past the inner end of open_range (e.g. microwave: value < -1.3) and closed when within
        closed_range; aim slightly past that boundary rather than for the joint limit. A hinge door rotates about `axis` through `anchor`; its open_direction is the
        outward normal of the face it closes (the side you reach in from). A drawer slides along `axis`; its
        open_direction is the direction to pull the handle to open it."""
        j = self._part(part)[0]
        m, d = self.model, self.sim.data
        st = self.inner.object_states_dict[part]
        open_dir = self._open_direction(part, j)
        owner = part if part in self.inner.fixtures_dict else self.inner.object_states_dict[part].parent_name
        art = self.inner.get_object(owner).object_properties.get("articulation", {})
        geo = self._door_geometry(part, j)
        return {
            **geo,
            "open_range": tuple(art.get("default_open_ranges") or ()),
            "closed_range": tuple(art.get("default_close_ranges") or ()),
            "open_direction": tuple(np.round(open_dir, 3)),
            "type": "hinge" if m.jnt_type[j] == JNT_HINGE else "slide",
            "value": float(d.qpos[m.jnt_qposadr[j]]),
            "range": tuple(float(x) for x in m.jnt_range[j]),
            "is_open": _maybe(st.is_open),
            "is_closed": _maybe(st.is_close),
            "axis": tuple(np.array(d.xaxis[j])),
            "anchor": np.array(d.xanchor[j]),
        }

    def _door_geometry(self, part, j):
        m, d = self.model, self.sim.data
        _, n, _, _, _ = self._handle_info(part)
        out = {"normal": tuple(np.round(n, 4))}
        if m.jnt_type[j] != JNT_HINGE:
            return out
        boxes = [g for g in self._geoms_of_bodies(self._body_subtree(m.jnt_bodyid[j])) if m.geom_type[g] == GEOM_BOX]
        if not boxes:
            return out
        big = max(boxes, key=lambda g: np.prod(m.geom_size[g]))
        Rg = np.array(d.geom_xmat[big]).reshape(3, 3)
        size = np.array(m.geom_size[big])
        anchor, axis = np.array(d.xanchor[j]), np.array(d.xaxis[j])
        c = np.array(d.geom_xpos[big])
        v = c - anchor
        v -= axis * (v @ axis)
        v -= n * (v @ n)
        e = v / np.linalg.norm(v)
        half_e = float(np.abs(Rg.T @ e) @ size)
        half_n = float(np.abs(Rg.T @ n) @ size)
        half_z = float(np.abs(Rg.T @ np.array([0, 0, 1.0])) @ size)
        out.update({"edge_direction": tuple(np.round(e, 4)), "width": round(float(np.linalg.norm(v) + half_e), 4),
                    "thickness": round(2 * half_n, 4), "face_offset": round(float((c - anchor) @ n), 4),
                    "top_z": round(float(c[2] + half_z), 4), "bottom_z": round(float(c[2] - half_z), 4)})
        return out

    def _open_direction(self, part, j):
        """Slide: unit vector to pull the handle to open. Hinge: outward normal of the face the closed door covers."""
        m, d = self.model, self.sim.data
        owner_name = part if part in self.inner.fixtures_dict else self.inner.object_states_dict[part].parent_name
        obj = self.inner.get_object(owner_name)
        art = obj.object_properties.get("articulation", {})
        open_r, close_r = art.get("default_open_ranges"), art.get("default_close_ranges")
        sign = -1.0 if (open_r and close_r and np.mean(open_r) < np.mean(close_r)) else 1.0
        axis = np.array(d.xaxis[j])
        if m.jnt_type[j] == JNT_SLIDE:
            return sign * axis
        # hinge: where would the door's collision geoms be at the closed angle?
        anchor = np.array(d.xanchor[j])
        q = float(d.qpos[m.jnt_qposadr[j]])
        q_closed = float(np.mean(close_r)) if close_r else 0.0
        from robosuite.utils import transform_utils as T
        Rq = T.quat2mat(T.axisangle2quat(axis * (q_closed - q)))
        geoms = self._geoms_of_bodies(self._body_subtree(m.jnt_bodyid[j]))
        pts = np.array([Rq @ (np.array(d.geom_xpos[g]) - anchor) + anchor for g in geoms])
        lo, hi = self._aabb(owner_name, exclude_moving=True)
        c = pts.mean(0)
        best, normal = np.inf, np.zeros(3)
        for k in range(2):  # horizontal faces only
            for s_, face in ((-1, lo[k]), (1, hi[k])):
                dist = abs(c[k] - face)
                if dist < best:
                    best, normal = dist, np.eye(3)[k] * s_
        return normal

    @primitive
    def is_open(self, part: str) -> bool:
        """True if the door/drawer counts as open for task success."""
        self._part(part)
        return bool(self.inner.object_states_dict[part].is_open())

    @primitive
    def is_closed(self, part: str) -> bool:
        """True if the door/drawer counts as closed for task success."""
        self._part(part)
        return bool(self.inner.object_states_dict[part].is_close())

    @primitive
    def get_handle_pose(self, part: str) -> "Pose":
        """Center of the handle of a door/drawer (it moves as the part opens)."""
        m, d = self.model, self.sim.data
        j = self._part(part)[0]
        bodies = self._body_subtree(m.jnt_bodyid[j])
        geoms = self._geoms_of_bodies(bodies, collision_only=False)
        import mujoco

        def mat_name(g):
            mid = m.geom_matid[g]
            return (mujoco.mj_id2name(m._model, mujoco.mjtObj.mjOBJ_MATERIAL, mid) or "") if mid >= 0 else ""
        named = [g for g in geoms if "handle" in (m.geom_id2name(g) or "") or "handle" in mat_name(g)]
        if named:
            pts = [np.mean(self._geom_aabb(g), axis=0) for g in named]
            return np.mean(pts, axis=0)
        # No labelled handle: take the geom farthest from the hinge axis (doors) / joint origin (drawers).
        anchor, axis = np.array(d.xanchor[j]), np.array(d.xaxis[j])

        def dist(g):
            v = np.array(d.geom_xpos[g]) - anchor
            if m.jnt_type[j] == JNT_HINGE:
                v = v - axis * (v @ axis)
            return np.linalg.norm(v)
        cands = [g for g in geoms if m.geom_type[g] in (GEOM_CAPSULE, GEOM_CYLINDER)] or geoms
        return np.array(d.geom_xpos[max(cands, key=dist)])

    @primitive
    def get_table_z(self) -> float:
        """Height of the table top (objects resting on the table have their bottom here)."""
        return self._table_z()

    @primitive
    def get_gripper_pose(self) -> "Pose":
        """Current position of the point between the gripper fingertips."""
        return self._eef()[0]

    @primitive
    def is_grasping(self, name: str) -> bool:
        """True if both gripper fingers are in contact with `name` (an object or an articulated part's fixture)."""
        left = right = False
        for i in range(self.sim.data.ncon):
            c = self.sim.data.contact[i]
            for g_self, g_other in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                n = self.model.geom_id2name(g_self) or ""
                if not n.startswith("gripper0_"):
                    continue
                owner = self._geom_owner(g_other)
                if owner != name:
                    continue
                if "finger1" in n or "left" in n:
                    left = True
                elif "finger2" in n or "right" in n:
                    right = True
        return left and right

    # ------------------------------------------------------------------ actions
    @primitive
    def move_to(self, pose: "Pose", yaw: "float | None" = None, tilt: "float | None" = None, max_steps: int = 200,
                tolerance: float = 0.01) -> "Pose":
        """Move the fingertip point to `pose` along a straight line, holding the gripper state.
        yaw/tilt default to the current commanded orientation (so a held object is not rotated).
        Orientation: tilt=0 points the gripper straight down; tilt=pi/2 points it horizontally.
        It points along (cos(yaw)*sin(tilt), sin(yaw)*sin(tilt), -cos(tilt)); yaw=0 is +x (away from the robot).
        With tilt=0, yaw rotates the hand about vertical: the fingers close along the world y axis at yaw=0,
        along x at yaw=pi/2. Reorienting by much more than 90 degrees in one move can hit wrist limits:
        go through go_home() or an intermediate orientation. Returns the reached pose. Raises PrimitiveError if blocked or out of reach
        (the message lists what the arm/gripper is touching)."""
        target = np.asarray(pose, dtype=float)
        cur_yaw, cur_tilt = _yaw_tilt(self._target[1])
        yaw = cur_yaw if yaw is None else float(yaw)
        tilt = cur_tilt if tilt is None else float(tilt)
        R_goal = gripper_rotation(yaw, tilt)
        # A parallel-jaw gripper is symmetric under a half turn about its approach axis: use whichever of the
        # two equivalent hand rolls is closer to the current orientation (keeps the wrist away from its limits).
        R_alt = R_goal @ np.diag([-1.0, -1.0, 1.0])
        R_now = self._eef()[1]
        if np.linalg.norm(_rot_err(R_alt, R_now)) < np.linalg.norm(_rot_err(R_goal, R_now)):
            R_goal = R_alt
        if not np.all(np.isfinite(target)):
            raise PrimitiveError(f"invalid target {target}")
        self._target = (target, R_goal)
        best, stall, settled = np.inf, 0, 0
        for k in range(max_steps):
            self._step(self._servo_action(target, R_goal))
            p, R = self._eef()
            err = np.linalg.norm(target - p)
            rerr = np.linalg.norm(_rot_err(R_goal, R))
            settled = settled + 1 if (err < tolerance and rerr < 0.1) else 0
            if settled >= 3:
                break
            score = err + 0.05 * rerr  # 0.1 rad of rotation counts like 5 mm
            if score < best - 1e-3:
                best, stall = score, 0
            else:
                stall += 1
            if stall >= 30:
                break
        p, R = self._eef()
        err = float(np.linalg.norm(target - p))
        rerr = float(np.linalg.norm(_rot_err(R_goal, R)))
        self._say(f"move_to({target[0]:.3f}, {target[1]:.3f}, {target[2]:.3f}, yaw={yaw:.2f}, tilt={tilt:.2f})"
                  f" -> err {err * 100:.1f} cm, {np.degrees(rerr):.0f} deg")
        if err > max(3 * tolerance, 0.03) or rerr > 0.25:
            self._target = (p, R_goal)
            touching = self._contact_report()
            raise PrimitiveError(
                f"move_to stopped {err * 100:.1f} cm / {np.degrees(rerr):.0f} deg short of target at {np.round(p, 3).tolist()}"
                + (f"; in contact with {touching}" if touching else "; target may be out of reach"))
        return p

    @primitive
    def move_by(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> "Pose":
        """Move the gripper by a relative offset (meters), keeping its current commanded orientation."""
        p, _ = self._eef()
        return self.move_to(p + np.array([dx, dy, dz]))

    # ---- grasp planning helpers
    def _intervals(self, name):
        """Collision geometry of an object as world AABB boxes (lo, hi)."""
        bodies = self._entity_bodies(name)
        return [self._geom_aabb(g) for g in self._geoms_of_bodies(bodies)]

    def _plan_topdown_grasps(self, name, res=0.004, opening=0.08):
        boxes = self._intervals(name)
        lo = np.min([b[0] for b in boxes], axis=0)
        hi = np.max([b[1] for b in boxes], axis=0)
        table_z = self._table_z()
        xs = np.arange(lo[0] - 0.05, hi[0] + 0.05, res)
        ys = np.arange(lo[1] - 0.05, hi[1] + 0.05, res)

        def occupied(pts_xy, z_lo, z_hi):
            """For each xy point: does any box overlap the z interval [z_lo, z_hi] there?"""
            out = np.zeros(len(pts_xy), bool)
            for a, b in boxes:
                if b[2] < z_lo or a[2] > z_hi:
                    continue
                out |= ((pts_xy[:, 0] >= a[0]) & (pts_xy[:, 0] <= b[0])
                        & (pts_xy[:, 1] >= a[1]) & (pts_xy[:, 1] <= b[1]))
            return out

        def top_at(pts_xy):
            h = np.full(len(pts_xy), -np.inf)
            for a, b in boxes:
                m = ((pts_xy[:, 0] >= a[0]) & (pts_xy[:, 0] <= b[0]) & (pts_xy[:, 1] >= a[1]) & (pts_xy[:, 1] <= b[1]))
                h[m] = np.maximum(h[m], b[2])
            return h

        X, Y = np.meshgrid(xs, ys, indexing="ij")
        grid = np.stack([X.ravel(), Y.ravel()], 1)
        H = top_at(grid)
        center = (lo + hi) / 2
        cands = []
        material = grid[np.isfinite(H) & (H > lo[2] + 0.3 * (hi[2] - lo[2]))]
        if len(material) > 400:
            material = material[np.random.RandomState(0).choice(len(material), 400, replace=False)]
        half = opening / 2 + 0.008  # finger centre distance from the grasp centre when open
        for c in material:
            z_top = top_at(c[None])[0]
            zg = max(z_top - 0.02, lo[2] + 0.015, table_z + 0.012)
            for yaw in np.linspace(-np.pi / 2, np.pi / 2, 8, endpoint=False):
                u = np.array([-np.sin(yaw), np.cos(yaw)])
                v = np.array([u[1], -u[0]])
                # finger footprints (2 cm along v, 1 cm along u) must be free from zg up
                fp = np.array([c + sgn * half * u + t * v + w * u for sgn in (-1, 1)
                               for t in (-0.01, 0.0, 0.01) for w in (-0.005, 0.005)])
                if occupied(fp, zg - 0.005, zg + 0.08).any():
                    continue
                # material between the fingers at the grasp height, narrower than the opening
                ts = np.linspace(-half + 0.008, half - 0.008, 41)
                seg = c[None] + ts[:, None] * u[None]
                occ = occupied(seg, zg - 0.003, zg + 0.003)
                if not occ.any():
                    continue
                width = ts[occ].max() - ts[occ].min()
                if width > opening - 0.012:
                    continue
                mid = c + u * (ts[occ].max() + ts[occ].min()) / 2
                cands.append({"point": np.array([mid[0], mid[1], zg]), "yaw": float(yaw), "width": float(width)})
        return cands, center

    @primitive
    def grasp(self, name: str, near: "Pose | None" = None, yaw: "float | None" = None) -> dict:
        """Top-down grasp of an object: plans a grasp from its shape (e.g. a mug's rim or handle, a bowl's edge),
        opens the gripper, approaches from 10 cm above, closes, and checks the object is held. Does NOT lift.
        `near`: prefer the grasp point closest to this position (choose which side of the object to hold);
        default is closest to the object's center. `yaw`: prefer this hand yaw.
        Returns {'grasp_point': Pose, 'yaw': float, 'offset': Pose} where offset = grasp_point - get_pose(name);
        while held, the object's center is at gripper_pose - offset. Raises PrimitiveError if no grasp works."""
        cands, center = self._plan_topdown_grasps(name)
        if not cands:
            raise PrimitiveError(f"no top-down grasp found for '{name}' (too wide for the 8 cm gripper?)")
        ref = np.asarray(near, float) if near is not None else center

        def cost(c):
            k = np.linalg.norm(c["point"][:2] - ref[:2])
            if yaw is not None:
                dy = abs((c["yaw"] - yaw + np.pi / 2) % np.pi - np.pi / 2)
                k += 0.05 * dy
            return k - 0.2 * c["point"][2]  # mild preference for higher grasps
        cands.sort(key=cost)
        errors = []
        for c in cands[:3]:
            p, g_yaw = c["point"], c["yaw"]
            try:
                self.open_gripper()
                self.move_to(p + np.array([0, 0, 0.10]), yaw=g_yaw)
                self.move_to(p, yaw=g_yaw, tolerance=0.006)
                held = self.close_gripper()
            except PrimitiveError as e:
                errors.append(str(e))
                held = None
            if held == name:
                self._say(f"grasp({name}) ok at {np.round(p, 3).tolist()} yaw {g_yaw:.2f}")
                return {"grasp_point": p, "yaw": g_yaw, "offset": p - self.get_pose(name)}
            errors.append(f"closed on {held!r} at {np.round(p, 3).tolist()}")
            self.open_gripper()
            gp = self.get_gripper_pose()
            try:
                self.move_to(np.array([gp[0], gp[1], max(gp[2], p[2] + 0.10)]), yaw=g_yaw)
            except PrimitiveError:
                pass
        raise PrimitiveError(f"grasp('{name}') failed: " + " | ".join(errors[-3:]))

    def _handle_info(self, part):
        m, d = self.model, self.sim.data
        j = self._part(part)[0]
        h = self.get_handle_pose(part)
        # door/drawer front normal now
        n = np.array(self._open_direction(part, j))
        if m.jnt_type[j] == JNT_HINGE:
            from robosuite.utils import transform_utils as T
            owner = part if part in self.inner.fixtures_dict else self.inner.object_states_dict[part].parent_name
            close_r = self.inner.get_object(owner).object_properties["articulation"].get("default_close_ranges")
            q = float(d.qpos[m.jnt_qposadr[j]])
            q_closed = float(np.mean(close_r)) if close_r else 0.0
            n = T.quat2mat(T.axisangle2quat(np.array(d.xaxis[j]) * (q - q_closed))) @ n
        # handle bar direction = longest extent of the handle geoms
        bodies = self._body_subtree(m.jnt_bodyid[j])
        geoms = [g for g in self._geoms_of_bodies(bodies, collision_only=False)
                 if np.linalg.norm(np.mean(self._geom_aabb(g), 0) - h) < 0.08]
        lo = np.min([self._geom_aabb(g)[0] for g in geoms], 0)
        hi = np.max([self._geom_aabb(g)[1] for g in geoms], 0)
        ext = hi - lo
        n = n / np.linalg.norm(n)
        kind = "vertical" if ext[2] >= max(ext[0], ext[1]) else "horizontal"
        # distance from the handle bar's axis to the door/drawer face behind it (along -n), and the bar radius
        door = [g for g in self._geoms_of_bodies(bodies) if m.geom_type[g] == GEOM_BOX]
        face_dist, bar_r = 0.03, 0.01
        if door:
            big = max(door, key=lambda g: np.prod(m.geom_size[g]))
            Rg = np.array(d.geom_xmat[big]).reshape(3, 3)
            half_n = float(np.abs(Rg.T @ n) @ np.array(m.geom_size[big]))
            face_dist = float((h - np.array(d.geom_xpos[big])) @ n - half_n)
        bars = [g for g in geoms if m.geom_type[g] in (GEOM_CAPSULE, GEOM_CYLINDER)]
        if bars:
            bar_r = float(min(m.geom_size[g][0] for g in bars))
        self._last_handle_z = (float(lo[2]), float(hi[2]))
        return h, n, kind, face_dist, bar_r

    @primitive
    def grasp_handle(self, part: str, height: float = 0.75) -> dict:
        """Grasp the handle of a door/drawer (see get_articulated_parts). A vertical handle is grasped with the
        gripper horizontal, pointing into the door; a horizontal handle is grasped from above. The grip holds by
        friction: pull in small steps and re-check is_grasping; a handle can slip out after a large swing.
        height: where along a vertical handle to grasp, 0 = bottom, 1 = top (default high, so the hand clears
        objects standing in the door's swing path).
        Returns {'handle': Pose, 'yaw': float, 'tilt': float, 'normal': (x, y, z)} where normal is the outward
        normal of the door/drawer front at its current angle. Keep the returned tilt in later move_to calls while
        holding the handle (and, for a hinged door, add the door's rotation to yaw)."""
        h, n, kind, face_dist, bar_r = self._handle_info(part)
        owner = part if part in self.inner.fixtures_dict else self.inner.object_states_dict[part].parent_name
        if kind == "vertical":
            # Horizontal gripper pointing into the door, fingers closing around the bar. (A side approach that hooks
            # the bar needs the hand pointing along the door face, which this arm often can't reach.)
            z_lo, z_hi = self._last_handle_z
            margin = 0.025  # stay clear of the standoffs at the bar's ends
            h = h.copy()
            h[2] = (z_lo + margin) + float(np.clip(height, 0, 1)) * ((z_hi - margin) - (z_lo + margin))
            a = -n
            g_yaw, tilt = float(np.arctan2(a[1], a[0])), np.pi / 2
            pre, at = h + n * 0.10, h + n * 0.005
        else:
            g_yaw, tilt = float(np.arctan2(-n[0], n[1])), 0.0
            g_yaw = (g_yaw + np.pi / 2) % np.pi - np.pi / 2
            pre, at = h + np.array([0, 0, 0.08]), h + np.array([0, 0, -0.005])
        self.open_gripper()
        if tilt > 0.5:  # reorient above the pre-grasp point first; big rotations close to obstacles stall
            self.move_to(pre + np.array([0, 0, 0.10]), yaw=g_yaw, tilt=tilt / 2, max_steps=250)
            self.move_to(pre + np.array([0, 0, 0.10]), yaw=g_yaw, tilt=tilt, max_steps=250)
        self.move_to(pre, yaw=g_yaw, tilt=tilt)
        self.move_to(at, yaw=g_yaw, tilt=tilt, tolerance=0.006)
        held = self.close_gripper()
        if held != owner:
            raise PrimitiveError(f"grasp_handle('{part}') closed on {held!r}, handle at {np.round(h, 3).tolist()}")
        return {"handle": h, "yaw": g_yaw, "tilt": tilt, "normal": tuple(np.round(n, 3))}

    @primitive
    def go_home(self) -> "Pose":
        """Return the arm to its starting configuration (gripper above the table, pointing down, yaw=0),
        keeping the gripper state. Use it to recover after a failed move or before a large reorientation."""
        for k in range(300):
            q = self._arm_q()
            dq = self._q_home - q
            if np.abs(dq).max() < 0.02:
                break
            n = np.abs(dq).max()
            if n > 0.25:
                dq *= 0.25 / n
            tp, tR = self._fk(q + dq)
            self._step(self._servo_action(tp, tR, max_trans=1.0, max_rot=0.6))
        p, _ = self._eef()
        self._target = (p, gripper_rotation(0.0, 0.0))
        err = float(np.abs(self._arm_q() - self._q_home).max())
        self._say(f"go_home -> max joint error {np.degrees(err):.1f} deg")
        if err > 0.1:
            raise PrimitiveError(f"go_home stopped {np.degrees(err):.0f} deg from home; in contact with "
                                 f"{sorted(set(self._contacts('gripper0_') + self._contacts('robot0_')))}")
        return p

    @primitive
    def open_gripper(self) -> None:
        """Open the gripper (releases whatever is held)."""
        self.grip_cmd = -1.0
        self._hold(15)
        self._say("open_gripper")

    @primitive
    def close_gripper(self) -> "str | None":
        """Close the gripper. Returns the name of the object/fixture now held between both fingers, or None."""
        self.grip_cmd = 1.0
        self._hold(20)
        held = None
        for name in list(self.inner.objects_dict) + list(self.inner.fixtures_dict):
            if self.is_grasping(name):
                held = name
                break
        self._say(f"close_gripper -> holding {held}")
        return held

    # ------------------------------------------------------------------ not exposed to the LLM
    def describe(self) -> dict:
        prims = {}
        for name in dir(self):
            fn = getattr(self, name)
            if callable(fn) and getattr(fn, "__is_primitive__", False):
                sig = str(inspect.signature(fn)).replace('"', "").replace("'", "")
                prims[name] = {"signature": sig, "doc": inspect.getdoc(fn) or ""}
        return prims

    def scene(self, positions: bool = True) -> str:
        """The scene as text. positions=False leaves out every ground-truth position, size and direction (names,
        joint types and open/closed states only): use it together with scene_image()."""
        if not positions:
            lines = ["Robot: Franka Panda at the table edge, facing +x (world frame: +x away from the robot, "
                     "+y to the robot's left, +z up).",
                     "Objects: " + ", ".join(self.get_object_names()),
                     "Fixtures: " + ", ".join(n for n in self.get_fixture_names() if "table" not in n)]
            parts = self.get_articulated_parts()
            if parts:
                lines.append("Articulated parts:")
                for p in parts:
                    j = self.get_joint(p)
                    lines.append(f"  {p}: {j['type']}, " + ("open" if j["is_open"] else "closed" if j["is_closed"]
                                 else "partly open" if j["is_open"] is not None else "open/closed undefined"))
            lines.append("Regions: " + ", ".join(self.get_region_names()))
            return "\n".join(lines)
        lines = [f"Robot: Franka Panda at the table edge, around x=-0.6, facing +x. +y is the robot's left. "
                 f"Table top is at z~{self._table_z():.3f}. Gripper starts at {np.round(self._eef()[0], 3).tolist()}.",
                 "Objects:"]
        for n in self.get_object_names():
            b = self.get_bbox(n)
            lines.append(f"  {n}: center {np.round(self.get_pose(n), 3).tolist()}, size {np.round(b['size'], 3).tolist()}")
        lines.append("Fixtures:")
        for n in self.get_fixture_names():
            if "table" in n:
                continue
            b = self.get_bbox(n)
            lines.append(f"  {n}: center {np.round(self.get_pose(n), 3).tolist()}, size {np.round(b['size'], 3).tolist()}")
        parts = self.get_articulated_parts()
        if parts:
            lines.append("Articulated parts:")
            for p in parts:
                j = self.get_joint(p)
                lines.append(f"  {p}: {j['type']}, {'open' if j['is_open'] else 'closed' if j['is_closed'] else 'partly open' if j['is_open'] is not None else 'open/closed undefined'},"
                             f" opens toward {list(j['open_direction'])}"
                             f" (value {j['value']:.3f}, range {np.round(j['range'], 3).tolist()}),"
                             f" handle at {np.round(self.get_handle_pose(p), 3).tolist()}")
        lines.append("Regions: " + ", ".join(self.get_region_names()))
        return "\n".join(lines)

    def _table_z(self):
        m = self.model
        tops = [self._geom_aabb(g)[1][2] for g in range(m.ngeom)
                if "table" in (m.body_id2name(m.geom_bodyid[g]) or "") and (m.geom_contype[g] or m.geom_conaffinity[g])]
        return float(max(tops)) if tops else float("nan")

    def state(self) -> dict:
        goals = self.inner.parsed_problem["goal_state"]
        return {
            "success": bool(self.inner._check_success()),
            "goal": {" ".join(map(str, g)): bool(self.inner._eval_predicate(g)) for g in goals},
            "holding": next((n for n in self.inner.objects_dict if self.is_grasping(n)), None),
            "steps": self.steps,
            "object_positions": {n: [round(float(v), 3) for v in self.get_pose(n)] for n in self.inner.objects_dict},
            "last_actions": self.log[-6:],
        }


def _maybe(fn):
    """bool(fn()), or None where LIBERO does not define the state (e.g. multi-drawer cabinet body, stove knob)."""
    try:
        return bool(fn())
    except NotImplementedError:
        return None


def _yaw_tilt(R):
    """Inverse of gripper_rotation for the approach axis (good enough for move_by)."""
    approach = R[:, 2]
    tilt = float(np.arccos(np.clip(-approach[2], -1, 1)))
    if tilt < 0.3:
        # yaw from the finger axis: at yaw=0 the gripper's y axis is world -y (R_TOP_DOWN)
        x = R[:, 0]  # finger axis; (0, 1, 0) at yaw=0, (-sin(yaw), cos(yaw), 0) in general
        return float(np.arctan2(-x[0], x[1])), 0.0
    return float(np.arctan2(approach[1], approach[0])), tilt


class _H264Writer:
    def __init__(self, path, width, height, fps=20):
        self.path = path
        ffmpeg = shutil.which("ffmpeg") or "/usr/bin/ffmpeg"
        self.proc = subprocess.Popen(
            [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
             "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)

    def write(self, frame):
        self.proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()


# ---------------------------------------------------------------------- JSON wire format
def to_wire(x):
    if isinstance(x, np.ndarray) and x.shape == (3,):
        return {"__pose__": [float(v) for v in x]}
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, dict):
        return {k: to_wire(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_wire(v) for v in x]
    return x


def from_wire(x):
    if isinstance(x, dict) and "__pose__" in x:
        return np.array(x["__pose__"], dtype=float)
    if isinstance(x, dict):
        return {k: from_wire(v) for k, v in x.items()}
    if isinstance(x, list):
        return [from_wire(v) for v in x]
    return x


def serve(sim: LiberoPrimitives, port: int):
    prims = sim.describe()
    control = {"describe": sim.describe, "scene": sim.scene, "state": sim.state, "reset": sim.reset,
               "configure": sim.configure, "episode_info": sim.episode_info,
               "language": lambda: sim.language,
               "close_video": sim.close_video, "log": lambda: sim.log, "keyframes": sim.keyframes_image,
               "scene_image": sim.scene_image}
    with Listener(("127.0.0.1", port), authkey=AUTHKEY) as listener:
        print(f"[libero_server] ready on 127.0.0.1:{port}  task: {sim.language!r}", flush=True)
        while True:
            conn = listener.accept()
            try:
                while True:
                    try:
                        req = json.loads(conn.recv_bytes())
                    except EOFError:
                        break
                    name, args, kwargs = req["name"], from_wire(req.get("args", [])), from_wire(req.get("kwargs", {}))
                    if name == "shutdown":
                        sim.close_video()
                        conn.send_bytes(json.dumps({"ok": None}).encode())
                        return
                    fn = control.get(name) or (getattr(sim, name) if name in prims else None)
                    if fn is None:
                        resp = {"error": "AttributeError", "message": f"no primitive '{name}'"}
                    else:
                        try:
                            resp = {"ok": to_wire(fn(*args, **kwargs))}
                        except PrimitiveError as e:
                            resp = {"error": "PrimitiveError", "message": str(e)}
                        except EpisodeOver as e:
                            resp = {"error": "EpisodeOver", "message": str(e)}
                        except Exception as e:  # noqa: BLE001
                            resp = {"error": type(e).__name__, "message": str(e),
                                    "traceback": traceback.format_exc(limit=4)}
                        if name in MOTION_PRIMS:
                            sim._add_keyframe(_fmt_call(name, args, kwargs), failed="error" in resp)
                    conn.send_bytes(json.dumps(resp).encode())
            finally:
                conn.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bddl", required=True)
    ap.add_argument("--port", type=int, default=6010)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--init-file", default=None, help="LIBERO .init/.pruned_init file (optional)")
    ap.add_argument("--init-index", type=int, default=0)
    ap.add_argument("--video-dir", default=None)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    sim = LiberoPrimitives(a.bddl, a.seed, a.init_file, a.init_index, a.video_dir, verbose=not a.quiet)

    # Exit if the process that started us dies (e.g. the GUI was killed), instead of lingering on the port.
    import threading
    import time

    parent = os.getppid()

    def watch_parent():
        while True:
            time.sleep(2)
            if os.getppid() != parent:
                sim.close_video()
                os._exit(0)
    threading.Thread(target=watch_parent, daemon=True).start()
    serve(sim, a.port)


if __name__ == "__main__":
    sys.exit(main())
