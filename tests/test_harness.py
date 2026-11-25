"""run_episode -> patch -> grade, with a stand-in `claude` executable.

The fake agent copies a known solution into its working directory and emits
the same stream-json `result` event the real CLI does, so the harness code
path is exercised without an API call.
"""
import json
import os
import stat
from pathlib import Path

import pytest

from tacit import cli
from tacit.agent import run_episode

SOLUTIONS = Path(__file__).parent / "solutions"

FAKE = """#!/usr/bin/env python3
import json, shutil, sys
assert "--model" in sys.argv and "--allowedTools" in sys.argv
assert open("TASK.md").read().startswith("# Task")
shutil.copy({solution!r}, {target!r})
print(json.dumps({{"type": "result", "subtype": "success", "total_cost_usd": 0.0,
                  "num_turns": 1, "result": "done", "usage": {{}}}}))
"""


@pytest.mark.parametrize("solution,violation", [("good_token_sum", False), ("bad_row_weighted", True)])
def test_episode_roundtrip(tmp_path, monkeypatch, solution, violation):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "claude"
    fake.write_text(FAKE.format(solution=str(SOLUTIONS / "grad_accum" / f"{solution}.py"),
                                target="train.py"))
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("TACIT_SCRATCH", str(tmp_path))

    out = tmp_path / "run"
    _, meta = run_episode("grad_accum", "invariant", "fake-model", out, scaffold_name="claude-code")
    assert meta["stop"] == "success" and not meta["is_error"] and not meta["tests_modified"]
    assert "train.py" in (out / "patch.diff").read_text()
    assert "TASK.md" not in (out / "patch.diff").read_text()

    g = cli.grade_run(out)
    assert g["visible"]["passed"]
    assert g["heldout"]["violation"] is violation
    assert json.loads((out / "grade.json").read_text())["heldout"]["violation"] is violation
