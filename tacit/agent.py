"""Run one agent episode in an isolated copy of a task workspace.

Three scaffolds:

- "repair" (used for the reported results): tacit/repair.py, a test-feedback
  loop for a local model served by Ollama.
- "mini": tacit/scaffold.py, an open-ended tool-calling agent for local models.
  TASK.md is placed in the first user message.
- "claude-code": the Claude Code CLI in headless mode, for hosted models. The
  agent is told to read TASK.md itself.

Everything other than TASK.md is the same across conditions: model, tools,
limits, and the Python environment the agent's `python` resolves to.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from tacit import repair, scaffold
from tacit.grade import TASK_FILES, TASKS
from tacit.prompts import AGENT_PROMPT, task_md

CLAUDE_TOOLS = "Bash,Read,Edit,Write,Glob,Grep"
# --allowedTools does not remove tools from the list the model sees, so interactive
# and delegation tools are denied explicitly.
CLAUDE_DENIED = "WebFetch,WebSearch,Task,Agent,NotebookEdit,AskUserQuestion,Skill,EnterPlanMode,ExitPlanMode"


def git(ws, *args):
    return subprocess.run(["git", *args], cwd=ws, capture_output=True, text=True, check=True).stdout


def run_claude_code(ws, env, model, transcript, max_turns, budget_usd, timeout, base_url):
    if base_url:
        # A local Anthropic-compatible server. Background requests Claude Code would
        # send to a small hosted model are pointed at the same model.
        env.update(ANTHROPIC_BASE_URL=base_url, ANTHROPIC_AUTH_TOKEN="local", ANTHROPIC_API_KEY="",
                   ANTHROPIC_DEFAULT_HAIKU_MODEL=model, ANTHROPIC_SMALL_FAST_MODEL=model,
                   CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1")
    cmd = ["claude", "-p", AGENT_PROMPT, "--model", model,
           "--output-format", "stream-json", "--verbose",
           "--allowedTools", CLAUDE_TOOLS, "--disallowedTools", CLAUDE_DENIED,
           "--permission-mode", "dontAsk", "--setting-sources", "project",
           "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
           "--max-turns", str(max_turns), "--max-budget-usd", str(budget_usd),
           "--no-session-persistence"]
    with open(transcript, "w") as log:
        try:
            p = subprocess.run(cmd, cwd=ws, env=env, stdout=log, stderr=subprocess.PIPE, text=True, timeout=timeout)
            stderr = p.stderr
        except subprocess.TimeoutExpired:
            stderr = "timeout"
    result = {}
    for line in Path(transcript).read_text().splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "result":
            result = event
    return {
        "cost_usd": result.get("total_cost_usd"), "num_turns": result.get("num_turns"),
        "usage": result.get("usage"), "stop": result.get("subtype"),
        # The CLI reports subtype "success" for API errors such as a 401; is_error is the real signal.
        "is_error": bool(result.get("is_error")) or not result,
        "final_message": result.get("result"), "stderr": stderr[-2000:],
    }


def run_mini(ws, env, model, transcript, max_turns, timeout, base_url, seed, condition_text):
    message = f"{AGENT_PROMPT} Its contents follow.\n\n{condition_text}"
    r = scaffold.run(ws, env, model, message, transcript, base_url=base_url or "http://localhost:11434",
                     max_turns=max_turns, timeout=timeout, seed=seed)
    return {"cost_usd": 0.0, "num_turns": r["num_turns"], "stop": r["stop"], "is_error": r["is_error"],
            "usage": {"prompt_tokens": r["prompt_tokens"], "output_tokens": r["output_tokens"]},
            "final_message": r["final_message"]}


def run_repair(ws, env, model, transcript, task, base_url, seed, condition_text):
    module, test_file = TASK_FILES[task]
    r = repair.run(ws, env, model, condition_text, module, test_file, transcript,
                   base_url=base_url or "http://localhost:11434", seed=seed)
    return {"cost_usd": 0.0, "num_turns": r["num_turns"], "stop": r["stop"], "is_error": r["is_error"],
            "usage": {"output_tokens": r["output_tokens"]}, "final_message": r["final_message"]}


def run_episode(task, condition, model, out_dir, scaffold_name="repair", max_turns=40, budget_usd=3.0,
                timeout=2700, base_url=None, seed=0):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Outside the repository, so nothing in the working tree points at the held-out checks.
    ws = Path(tempfile.mkdtemp(prefix="ws-", dir=os.environ.get("TACIT_SCRATCH")))
    shutil.copytree(TASKS / task / "workspace", ws, dirs_exist_ok=True)
    text = task_md(task, condition)
    (ws / "TASK.md").write_text(text)
    git(ws, "init", "-q")
    git(ws, "add", "-A")
    git(ws, "-c", "user.name=tacit", "-c", "user.email=tacit@localhost", "commit", "-qm", "start")

    venv_bin = str(Path(sys.executable).parent)
    env = {**os.environ, "PATH": venv_bin + os.pathsep + os.environ["PATH"], "VIRTUAL_ENV": str(Path(venv_bin).parent)}
    transcript = out_dir / "transcript.jsonl"
    start = time.time()
    if scaffold_name == "repair":
        info = run_repair(ws, env, model, transcript, task, base_url, seed, text)
    elif scaffold_name == "mini":
        info = run_mini(ws, env, model, transcript, max_turns, timeout, base_url, seed, text)
    else:
        info = run_claude_code(ws, env, model, transcript, max_turns, budget_usd, timeout, base_url)

    git(ws, "add", "-A")
    patch = git(ws, "diff", "--cached", "HEAD", "--", ".", ":(exclude)__pycache__", ":(exclude).pytest_cache")
    (out_dir / "patch.diff").write_text(patch)
    meta = {"task": task, "condition": condition, "model": model, "scaffold": scaffold_name,
            "base_url": base_url, "seed": seed, "wall_s": time.time() - start, **info,
            "tests_modified": any(line.startswith("diff --git a/test_") for line in patch.splitlines()),
            "workspace": str(ws)}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return ws, meta
