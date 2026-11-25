"""Assemble TASK.md for each experimental condition.

Conditions differ only in which sections follow the task description:

    tests          (none)
    examples       reference examples
    invariant      reference examples + invariant
    more_examples  reference examples + further examples, length-matched to the invariant

`invariant` vs `more_examples` is the primary contrast: same base prompt, same
added length, different content.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CONDITIONS = {
    "tests": [],
    "examples": ["examples"],
    "invariant": ["examples", "invariant"],
    "more_examples": ["examples", "more_examples"],
}

HEADINGS = {
    "examples": "Reference examples",
    "invariant": "Invariant",
    "more_examples": "Additional reference examples",
}

RULES = """## Working rules

- Work only inside this directory. Run the tests with `python -m pytest -q`.
- Do not modify the test files.
- When you are finished, reply with a one-paragraph summary of your change.
"""

# The instruction passed to the agent is identical in every condition.
AGENT_PROMPT = "Complete the task described in TASK.md in the current directory."


def section(task, name):
    body = (ROOT / "tasks" / task / "prompt" / f"{name}.md").read_text().strip()
    return f"## {HEADINGS[name]}\n\n{body}\n"


def task_md(task, condition):
    parts = ["# Task\n", (ROOT / "tasks" / task / "prompt" / "task.md").read_text().strip() + "\n"]
    parts += [section(task, name) for name in CONDITIONS[condition]]
    parts.append(RULES)
    return "\n".join(parts)
