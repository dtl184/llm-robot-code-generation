# code_as_policies

An LLM turns an instruction into a Python program that calls predefined robot primitives.
Along the way it can compose new reusable **tools**. These are saved to `tool_library/` and
offered back to the LLM on later prompts.

```
instruction ──► LLM: Qwen or Claude (primitives + tool library + scene) ──► {plan, new_tools[], program}
                    ▲                                                   │
                    │ error / failed success check                      ▼
                    └──────────── static check ─► exec on fresh env ─► success? ─► save new tools
```

## Layout
- `cap/primitives.py`: the `RobotAPI` base class with the `@primitive` decorator, plus `MockKitchen`, a
  symbolic world (mug, apple, microwave and drawer with handles) so everything runs without a simulator.
- `cap/library.py`: `ToolLibrary`. It stores one `.py` and one `.json` file per composed tool. The LLM sees only
  each tool's signature and docstring.
- `cap/executor.py`: AST checks (no imports, no private attributes, no unknown names, which catches
  made-up primitives before anything runs), then `exec` with a whitelist of builtins.
  This guards against mistakes. **It is not a security sandbox.**
- `cap/llm.py`: LLM backends. `OpenAICompatLLM` (vLLM serving Qwen on the lab GPU, the default) and `ClaudeLLM`.
- `cap/planner.py`: the LLM call (structured JSON output) and the retry loop. Each retry gets the error back
  and starts from a fresh environment. New tools are saved only after a successful run.
- `cap/libero_server.py`, `cap/libero_robot.py`: the LIBERO backend (below).
- `run.py`: the CLI (mock world, or `--bddl` for LIBERO).

## Run
```bash
~/anaconda3/bin/python -m venv .venv && .venv/bin/pip install -r requirements.txt
# Qwen (default): llm_config.json in the project root (gitignored, holds the key):
#   {"default": "qwen", "qwen": {"base_url": "http://192.168.0.167:9000/v1", "api_key": "...",
#    "model": "QuantTrio/Qwen3.6-27B-AWQ", "thinking": false}}
# or env CAP_LLM_BASE_URL / CAP_LLM_API_KEY / CAP_LLM_MODEL. For Claude: export ANTHROPIC_API_KEY=... and --llm claude
.venv/bin/python run.py "pick the mug and place it in the microwave"
.venv/bin/python run.py "put the mug and the apple in the microwave and close the door"   # reuses tools
```
Flags: `--llm qwen|claude`, `--thinking` (Qwen; slower, and it uses the 8k context), `--effort ...` (Claude only), `--attempts N`, `--no-commit`, `--library DIR`.

## GUI

```bash
.venv/bin/python gui/app.py            # http://127.0.0.1:7860 (in VS Code Remote, forward port 7860)
```
1. Pick a LIBERO task and click **Load scene** (starts the simulator, ~20 s). The scene text is what Claude sees.
2. Type an instruction (empty = the task's own) and click **Generate**. Claude's plan, new tools and program appear, and you can edit them.
3. **Run in LIBERO & record video**: resets the scene, runs the code, and shows the BDDL goal checklist, the video and a live log.
4. After a failed run, **Ask Claude to fix** sends the code that actually ran (with your edits) and the error back in the same
   conversation, optionally with a note from you.

There's also a tool library panel (save, delete, or add the verified reference tools) and **Load example program**
to try Run without Claude. If `ANTHROPIC_API_KEY` is missing or rejected, paste a key under *API key*. It is kept in the
GUI process's memory only. Videos go to `video_rollouts/gui/<task>/`. Pick the model (Qwen / Claude) above **Generate**. **Clear & start over** (above the program) forgets the plan, program, result and conversation, and resets the scene. Tests: `tests/test_gui.py` (scripted LLM).

Qwen's context is 8192 tokens. The prompt (primitives + library + scene) takes ~3k, and older fix turns are dropped to fit, so keep the tool library small.

## LIBERO

`cap/libero_server.py` runs a LIBERO / LIBERO-X scene in the `liberox` conda env (py3.9, robosuite 1.4).
`cap/libero_robot.py` starts that server as a subprocess and gives the planner its primitives over a local socket,
so the planner keeps its own Python (3.12, with the current Anthropic SDK). Every motion is an `env.step()` with LIBERO's
OSC_POSE delta actions. Success is LIBERO's own BDDL goal check, and on failure the LLM also sees each goal predicate's status.

```bash
.venv/bin/python run.py --bddl libero_tasks/KITCHEN_SCENE6_pick_the_mug_and_place_it_in_the_microwave.bddl
.venv/bin/python run.py --bddl ~/libero_x_eval/LIBERO-X/libero/libero/bddl_files/libero_10/KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it.bddl
```
The instruction defaults to the task's language. Each attempt is recorded to `video_rollouts/<task>/episode_NNN.mp4`
(agent view | wrist view). Tools are kept in `tool_library_libero/`. `--seed-tools` pre-loads the hand-verified tools below.

**Primitives** (docstrings are what the LLM sees; see `PRIMITIVES` in the prompt):
- perception: `get_object_names`, `get_fixture_names`, `get_region_names`, `get_articulated_parts`, `get_pose`,
  `get_bbox`, `get_region`, `get_table_z`, `get_joint` (hinge/slide state, open/closed ranges, axis, door geometry),
  `get_handle_pose`, `is_open`, `is_closed`, `get_gripper_pose`, `is_grasping`
- motion: `move_to(pose, yaw, tilt)` (straight-line OSC servo; raises `PrimitiveError` naming the contacts, e.g.
  `hand -> microwave_1 (door)`), `move_by`, `go_home` (joint-space recovery), `open_gripper`, `close_gripper`
- skills: `grasp(obj, near=, yaw=)` (top-down grasp planned from the object's collision geometry, e.g. a mug rim)
  and `grasp_handle(part, height=)`

**Verified without an LLM**: `examples/ref_*.py` are hand-written programs in the same form the LLM writes,
run through the same validator and executor:
- `ref_mug_microwave.py`: libero_10 "put the yellow and white mug in the microwave and close it": succeeds
- `ref_open_microwave.py`: custom closed-microwave "pick the mug and place it in the microwave": succeeds
  (move the mug out of the door's swing path, open the door by its handle, place the mug, push it in)
- `tests/test_libero_loop.py`: the full planner loop with a scripted LLM (a broken attempt, feedback, reset, a fixed attempt)

What those runs showed matters physically, and the LLM has to account for it: the hand can't pass the microwave's
front face (the top panel is in the way), so the mug is pushed in with a horizontal gripper. A handle grip slips after
about 75° of swing, so the door is finished by pushing. The arm's wrist sweeps the area in front of the microwave while
the door is being opened.

Not yet exercised: drawers and other articulated fixtures. `get_joint`/`grasp_handle` are written generically,
but LIBERO's cabinet handle meshes are visual-only (no collision), so pulling a drawer by its handle may not work.

## Plugging in a real simulator / robot
Subclass `RobotAPI` and implement methods marked `@primitive`, each with a clear docstring. The docstrings
*are* the API documentation the LLM sees. Also implement `scene_description()` and, if you want automatic
success checking, `state()`. Pass `make_env` as a function that returns a **reset** environment.
On hardware, run `solve()` in sim first and replay the final program, because a failed attempt
leaves the real world half-changed. `cap/libero_server.py` + `cap/libero_robot.py` show the pattern for a
simulator that needs its own Python environment.
