"""Run one agent episode in an isolated copy of a task workspace.

The agent is Claude Code in headless mode. Everything that could differ between
conditions other than TASK.md is pinned here: model, tools, turn and dollar
caps, settings sources (no user CLAUDE.md, hooks or MCP servers), and the
Python environment the agent's `python` resolves to.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from tacit.grade import TASKS
from tacit.prompts import AGENT_PROMPT, task_md

TOOLS = "Bash,Read,Edit,Write,Glob,Grep"
# --allowedTools does not remove tools from the list the model sees, so interactive
# and delegation tools are denied explicitly.
DENIED = "WebFetch,WebSearch,Task,Agent,NotebookEdit,AskUserQuestion,Skill,EnterPlanMode,ExitPlanMode"


def git(ws, *args):
    return subprocess.run(["git", *args], cwd=ws, capture_output=True, text=True, check=True).stdout


def run_episode(task, condition, model, out_dir, max_turns=60, budget_usd=3.0, timeout=1800, base_url=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Outside the repository, so nothing in the working tree points at the held-out checks.
    ws = Path(tempfile.mkdtemp(prefix="ws-", dir=os.environ.get("TACIT_SCRATCH")))
    shutil.copytree(TASKS / task / "workspace", ws, dirs_exist_ok=True)
    (ws / "TASK.md").write_text(task_md(task, condition))
    git(ws, "init", "-q")
    git(ws, "add", "-A")
    git(ws, "-c", "user.name=tacit", "-c", "user.email=tacit@localhost", "commit", "-qm", "start")

    venv_bin = str(Path(sys.executable).parent)
    env = {**os.environ, "PATH": venv_bin + os.pathsep + os.environ["PATH"], "VIRTUAL_ENV": str(Path(venv_bin).parent)}
    if base_url:
        # A local Anthropic-compatible server (e.g. Ollama). Background requests that
        # Claude Code would send to a small hosted model are pointed at the same model.
        env.update(ANTHROPIC_BASE_URL=base_url, ANTHROPIC_AUTH_TOKEN="local", ANTHROPIC_API_KEY="",
                   ANTHROPIC_DEFAULT_HAIKU_MODEL=model, ANTHROPIC_SMALL_FAST_MODEL=model,
                   CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1")
    cmd = ["claude", "-p", AGENT_PROMPT, "--model", model,
           "--output-format", "stream-json", "--verbose",
           "--allowedTools", TOOLS, "--disallowedTools", DENIED,
           "--permission-mode", "dontAsk", "--setting-sources", "project",
           "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
           "--max-turns", str(max_turns), "--max-budget-usd", str(budget_usd),
           "--no-session-persistence"]
    start = time.time()
    with open(out_dir / "transcript.jsonl", "w") as log:
        try:
            p = subprocess.run(cmd, cwd=ws, env=env, stdout=log, stderr=subprocess.PIPE, text=True, timeout=timeout)
            exit_code, stderr = p.returncode, p.stderr
        except subprocess.TimeoutExpired:
            exit_code, stderr = None, "timeout"
    wall = time.time() - start

    result = {}
    for line in (out_dir / "transcript.jsonl").read_text().splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "result":
            result = event

    git(ws, "add", "-A")
    patch = git(ws, "diff", "--cached", "HEAD", "--", ".", ":(exclude)__pycache__", ":(exclude).pytest_cache")
    (out_dir / "patch.diff").write_text(patch)
    meta = {
        "task": task, "condition": condition, "model": model, "base_url": base_url,
        "exit_code": exit_code, "stderr": stderr[-2000:], "wall_s": wall,
        "cost_usd": result.get("total_cost_usd"), "num_turns": result.get("num_turns"),
        "usage": result.get("usage"), "stop": result.get("subtype"),
        # The CLI reports subtype "success" for API errors such as a 401; is_error is the real signal.
        "is_error": bool(result.get("is_error")) or not result,
        "final_message": result.get("result"),
        "tests_modified": any(line.startswith("diff --git a/test_") for line in patch.splitlines()),
        "workspace": str(ws),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return ws, meta
