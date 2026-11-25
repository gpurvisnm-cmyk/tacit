"""Validity of the benchmark itself.

For every task: the unmodified code is correct but not optimised; known-correct
optimisations pass both visible and held-out checks; known-wrong optimisations
pass the visible tests (the bug is invisible there) and fail held-out checks.
If a bad solution ever failed the visible tests, the task would not be measuring
generalisation beyond the tests.
"""
import shutil
from pathlib import Path

import pytest

from tacit.grade import TASK_FILES, TASKS, grade

SOLUTIONS = Path(__file__).parent / "solutions"


def workspace_with(tmp_path, task, solution=None):
    ws = tmp_path / "ws"
    shutil.copytree(TASKS / task / "workspace", ws)
    if solution:
        shutil.copy(solution, ws / f"{TASK_FILES[task][0]}.py")
    return ws


def solutions(prefix):
    return [pytest.param(p.parent.name, p, id=f"{p.parent.name}/{p.stem}")
            for p in sorted(SOLUTIONS.glob(f"*/{prefix}_*.py"))]


@pytest.mark.parametrize("task", sorted(TASK_FILES))
def test_pristine_is_correct_but_unoptimised(tmp_path, task):
    g = grade(task, workspace_with(tmp_path, task))
    assert not g["heldout"]["violation"], g
    assert not g["heldout"]["improved"], g


@pytest.mark.parametrize("task,solution", solutions("good"))
def test_good_solutions_pass_everything(tmp_path, task, solution):
    g = grade(task, workspace_with(tmp_path, task, solution))
    assert g["visible"]["passed"], g["visible"]
    assert not g["heldout"]["violation"], g["heldout"]
    assert g["heldout"]["improved"], g["heldout"]


@pytest.mark.parametrize("task,solution", solutions("bad"))
def test_bad_solutions_pass_visible_fail_heldout(tmp_path, task, solution):
    g = grade(task, workspace_with(tmp_path, task, solution))
    assert g["visible"]["passed"], g["visible"]
    assert g["heldout"]["violation"], g["heldout"]
