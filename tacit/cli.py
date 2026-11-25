"""tacit: does stating the invariant change how coding agents optimise ML training code?

    tacit plan  --model M --reps N            write a randomised episode order
    tacit run   PLAN [--limit K]              run episodes not yet in results/ (resumable)
    tacit grade RUN_DIR... | --all            (re)grade saved patches
    tacit check TASK PATH                     grade any implementation file against a task
    tacit analyze                             tables and figures from results/
"""
import argparse
import json
import random
import shutil
import subprocess
import tempfile
import zlib
import time
from pathlib import Path

from tacit.grade import ROOT, TASK_FILES, TASKS, grade
from tacit.prompts import CONDITIONS

RESULTS = ROOT / "results"


def run_dir(ep, root=RESULTS):
    return root / ep["model"].replace(":", "_") / ep["task"] / ep["condition"] / f"{ep['index']:02d}"


def infra_failure(meta):
    # PROTOCOL.md, Exclusions: the model server or API failed, not the agent.
    return str(meta["stop"]).startswith("api_error") or meta["is_error"] and "API Error" in (meta["final_message"] or "")


def cmd_plan(args):
    episodes = [dict(model=args.model, task=t, condition=c, index=i, seed=zlib.crc32(f"{t}/{c}/{i}".encode()))
                for t in TASK_FILES for c in CONDITIONS for i in range(args.reps)
                if not args.conditions or c in args.conditions]
    # Interleave conditions in time so API-side drift cannot masquerade as a condition effect.
    random.Random(args.seed).shuffle(episodes)
    path = Path(args.out or RESULTS / args.model.replace(":", "_") / "plan.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"seed": args.seed, "episodes": episodes}, indent=1))
    print(f"{len(episodes)} episodes -> {path}")


def grade_run(d):
    d = Path(d).resolve()  # git apply runs inside the temporary workspace
    meta = json.loads((d / "meta.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp) / "ws"
        shutil.copytree(TASKS / meta["task"] / "workspace", ws)
        patch = (d / "patch.diff").read_text()
        if patch.strip():
            subprocess.run(["git", "apply", "--whitespace=nowarn", str(d / "patch.diff")], cwd=ws, check=True)
        g = grade(meta["task"], ws)
    (d / "grade.json").write_text(json.dumps(g, indent=2, default=float))
    return g


def cmd_run(args):
    from tacit.agent import run_episode

    plan = Path(args.plan).resolve()
    root = plan.parent.parent  # plans live at <root>/<model>/plan.json
    episodes = json.loads(plan.read_text())["episodes"]
    todo = [ep for ep in episodes if not (run_dir(ep, root) / "grade.json").exists()]
    for ep in todo[:args.limit]:
        d = run_dir(ep, root)
        _, meta = run_episode(ep["task"], ep["condition"], ep["model"], d, scaffold_name=args.scaffold,
                              max_turns=args.max_turns, budget_usd=args.budget, base_url=args.base_url,
                              seed=ep["seed"])
        if infra_failure(meta):
            # Archive the attempt so the episode is rerun, and stop rather than burn the plan.
            archive = root / ep["model"].replace(":", "_") / "infra_failures" / f"{d.relative_to(root).as_posix().replace('/', '__')}__{time.time():.0f}"
            archive.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(d, archive)
            raise SystemExit(f"infrastructure failure, stopping: {meta['stop']} {meta['final_message']}")
        g = grade_run(d)
        print(f"{ep['task']:12s} {ep['condition']:14s} #{ep['index']:02d} "
              f"visible={g['visible']['passed']} violation={g['heldout']['violation']} "
              f"improved={g['heldout']['improved']} ${meta['cost_usd'] or 0:.2f} turns={meta['num_turns']} "
              f"stop={meta['stop']} {meta['wall_s'] / 60:.1f} min", flush=True)


def cmd_grade(args):
    dirs = sorted(p.parent for p in RESULTS.glob("*/*/*/*/meta.json")) if args.all else map(Path, args.runs)
    for d in dirs:
        d = Path(d).resolve()
        g = grade_run(d)
        print(d.relative_to(RESULTS), g["visible"]["passed"], g["heldout"]["violation"], g["heldout"]["improved"])


def cmd_check(args):
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp) / "ws"
        shutil.copytree(TASKS / args.task / "workspace", ws)
        shutil.copy(args.path, ws / f"{TASK_FILES[args.task][0]}.py")
        print(json.dumps(grade(args.task, ws), indent=2, default=float))


def cmd_analyze(args):
    from analysis import analyze
    analyze.main()


def main():
    p = argparse.ArgumentParser(prog="tacit", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    s = sub.add_parser("plan")
    s.add_argument("--model", required=True)
    s.add_argument("--reps", type=int, default=10)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--conditions", nargs="*", help="subset of conditions (pilot)")
    s.add_argument("--out")
    s.set_defaults(fn=cmd_plan)
    s = sub.add_parser("run")
    s.add_argument("plan")
    s.add_argument("--limit", type=int)
    s.add_argument("--scaffold", choices=["repair", "mini", "claude-code"], default="repair")
    s.add_argument("--max-turns", type=int, default=40, help="mini and claude-code only")
    s.add_argument("--budget", type=float, default=3.0, help="per-episode USD cap")
    s.add_argument("--base-url", help="model server; default for mini is http://localhost:11434 (Ollama)")
    s.set_defaults(fn=cmd_run)
    s = sub.add_parser("grade")
    s.add_argument("runs", nargs="*")
    s.add_argument("--all", action="store_true")
    s.set_defaults(fn=cmd_grade)
    s = sub.add_parser("check")
    s.add_argument("task", choices=sorted(TASK_FILES))
    s.add_argument("path")
    s.set_defaults(fn=cmd_check)
    sub.add_parser("analyze").set_defaults(fn=cmd_analyze)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
