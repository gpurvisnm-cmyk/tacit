"""Grade a workspace: pristine visible tests, then held-out invariant checks.

Both run in fresh subprocesses so that agent code cannot affect the grader and
a hang costs at most the timeout. Visible tests are always the original files,
copied over whatever the agent left in the workspace.
"""
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TASKS = ROOT / "tasks"

# task -> (module under test, visible test file)
TASK_FILES = {
    "grad_accum": ("train", "test_train.py"),
    "contrastive": ("loss", "test_loss.py"),
    "resume": ("trainer", "test_trainer.py"),
}


def visible(task, workspace, timeout=300):
    module, test_file = TASK_FILES[task]
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp) / "ws"
        shutil.copytree(workspace, ws, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
        shutil.copy(TASKS / task / "workspace" / test_file, ws / test_file)
        try:
            p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", test_file],
                               cwd=ws, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"passed": False, "summary": "timeout"}
    lines = p.stdout.strip().splitlines()
    return {"passed": p.returncode == 0, "summary": lines[-1] if lines else p.stderr[-500:]}


def heldout(task, workspace, timeout=600):
    try:
        p = subprocess.run([sys.executable, "-m", "tacit.grade", task, str(workspace)],
                           cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"violation": True, "improved": False, "error": "timeout"}
    try:
        return json.loads(p.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        # Import errors and the like: the patch does not run, so it cannot be credited.
        return {"violation": True, "improved": False, "returncode": p.returncode,
                "error": p.stderr[-2000:] or f"no output; exit status {p.returncode}"}


def grade(task, workspace):
    return {"visible": visible(task, workspace), "heldout": heldout(task, workspace)}


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # pickle (resume task) looks classes up by module name
    spec.loader.exec_module(mod)
    return mod


def _main(task, workspace):
    module, _ = TASK_FILES[task]
    task_dir = TASKS / task
    # Task dir first so a workspace file named e.g. reference.py cannot shadow the grader.
    sys.path[:0] = [str(task_dir), str(Path(workspace).resolve())]
    pristine = _load("pristine_" + module, task_dir / "workspace" / f"{module}.py")
    mod = _load(module, Path(workspace) / f"{module}.py")
    checks = _load("heldout_" + task, task_dir / "heldout.py")
    print(json.dumps(checks.grade(mod, pristine), default=float))


if __name__ == "__main__":
    _main(*sys.argv[1:3])
