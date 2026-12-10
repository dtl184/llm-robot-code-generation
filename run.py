"""CLI.

Mock world (no simulator):
    python run.py "pick the mug and place it in the microwave"

LIBERO (any LIBERO / LIBERO-X BDDL file; the instruction defaults to the task's language):
    python run.py --bddl libero_tasks/KITCHEN_SCENE6_pick_the_mug_and_place_it_in_the_microwave.bddl
    python run.py --bddl <file.bddl> "open the microwave"            # override the instruction

Tools the LLM composes are saved to the library and offered back to it on later prompts.
"""
import argparse
from pathlib import Path

from cap import MockKitchen, Planner, ToolLibrary

ROOT = Path(__file__).resolve().parent

# Optional success checks for the mock world, keyed by instruction. Without one, "success" there
# only means the program ran without raising. LIBERO tasks use the BDDL goal instead.
MOCK_CHECKS = {
    "pick the mug and place it in the microwave":
        lambda env: env.state()["contents"]["mug"] == "microwave" and env.state()["holding"] is None,
    "put the apple in the drawer and close it":
        lambda env: env.state()["contents"]["apple"] == "drawer" and not env.state()["open"]["drawer"],
    "put the mug and the apple in the microwave and close the door":
        lambda env: env.state()["contents"]["mug"] == "microwave"
        and env.state()["contents"]["apple"] == "microwave" and not env.state()["open"]["microwave"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("instruction", nargs="?", help="defaults to the BDDL task's language with --bddl")
    ap.add_argument("--bddl", help="run in LIBERO on this task file instead of the mock world")
    ap.add_argument("--init-file", help="LIBERO init-state file (.init / .pruned_init); default: seeded reset")
    ap.add_argument("--init-index", type=int, default=0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--port", type=int, default=6010)
    ap.add_argument("--video-dir", default=None, help="default: video_rollouts/<task name>")
    ap.add_argument("--library", default=None, help="default: tool_library/ (mock) or tool_library_libero/")
    ap.add_argument("--seed-tools", action="store_true",
                    help="LIBERO: put the hand-verified reference tools from examples/ in the library first")
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--llm", choices=["qwen", "claude"], default=None,
                    help="planner model; default from llm_config.json (qwen if configured)")
    ap.add_argument("--no-vision", action="store_true",
                    help="don't send keyframe images of failed runs back to the model")
    ap.add_argument("--thinking", action="store_true", help="Qwen: enable thinking (slower, uses context)")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"],
                    help="Claude only")
    ap.add_argument("--no-commit", action="store_true", help="don't save new tools to the library")
    args = ap.parse_args()
    from cap.llm import make_llm
    llm = make_llm(args.llm, effort=args.effort, thinking=args.thinking or None)
    print(f"planner model: {llm.label}")

    if not args.bddl:
        if not args.instruction:
            ap.error("give an instruction (or --bddl for a LIBERO task)")
        planner = Planner(ToolLibrary(args.library or ROOT / "tool_library"), llm=llm, vision=not args.no_vision)
        result = planner.solve(args.instruction, make_env=MockKitchen,
                               success_fn=MOCK_CHECKS.get(args.instruction.strip().lower()),
                               max_attempts=args.attempts, commit_tools=not args.no_commit)
        print(f"\nSUCCESS={result.success} after {len(result.attempts)} attempt(s); final state: {result.env.state()}")
        return

    from cap.libero_robot import LiberoRobot

    library = ToolLibrary(args.library or ROOT / "tool_library_libero")
    if args.seed_tools:
        import sys
        sys.path.insert(0, str(ROOT / "examples"))
        from ref_mug_microwave import TOOLS
        from ref_open_microwave import OPEN_TOOL, PLACE_TOOL
        for t in [*TOOLS, OPEN_TOOL, PLACE_TOOL]:
            if t.name not in library.tools:
                library.add(t)
    video_dir = args.video_dir or ROOT / "video_rollouts" / Path(args.bddl).stem
    robot = LiberoRobot(args.bddl, port=args.port, seed=args.seed, init_file=args.init_file,
                        init_index=args.init_index, video_dir=str(video_dir))
    try:
        instruction = args.instruction or robot.language
        print(f"TASK: {instruction}\n\nSCENE:\n{robot.scene_description()}\n")
        planner = Planner(library, llm=llm, vision=not args.no_vision)
        result = planner.solve(instruction, make_env=robot.reset,
                               success_fn=lambda env: env.state()["success"],
                               max_attempts=args.attempts, commit_tools=not args.no_commit)
        print(f"\nSUCCESS={result.success} after {len(result.attempts)} attempt(s); final state: {robot.state()}")
        print(f"videos: {video_dir}/ (one episode per attempt; last: {robot.close_video()})")
    finally:
        robot.close()


if __name__ == "__main__":
    main()
