"""Test-feedback repair loop: the scaffold used for the local-model study.

The model sees the task, the file to change and the visible tests, and replies
with the complete new file. The harness writes it, runs the visible tests, and
on failure returns the test output and asks for a corrected file, up to
`attempts` times. There is no other tool. Compared with an open-ended agent this
removes exploration, which a 9B model on a laptop cannot afford (see
PROTOCOL.md, amendment A2), while keeping the one signal that matters here:
the agent can check its change against the visible tests and nothing else.
"""
import json
import re
import subprocess
import time
import urllib.request
from pathlib import Path

SYSTEM = """You are an expert machine-learning engineer. You will be given a task, \
a Python file, and its tests. Reply with the complete new contents of the file \
in a single ```python code block, followed by at most three sentences explaining \
the change."""

CODE = re.compile(r"```(?:python|py)?\n(.*?)```", re.S)


def chat(base_url, model, messages, options):
    body = {"model": model, "messages": messages, "stream": False, "think": False, "options": options}
    req = urllib.request.Request(f"{base_url}/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)


def run_tests(ws, env, test_file):
    try:
        p = subprocess.run(["python", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", test_file],
                           cwd=ws, env=env, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return False, "the tests timed out after 300 s"
    out = p.stdout + p.stderr
    return p.returncode == 0, out[-4000:]


def run(ws, env, model, task_text, module, test_file, transcript_path, base_url="http://localhost:11434",
        attempts=4, num_ctx=16384, seed=0):
    ws = Path(ws)
    source = (ws / f"{module}.py").read_text()
    tests = (ws / test_file).read_text()
    user = (f"{task_text}\n\n## `{module}.py`\n\n```python\n{source}```\n\n"
            f"## `{test_file}`\n\n```python\n{tests}```\n\n"
            f"Reply with the complete new contents of `{module}.py`.")
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    # A full task file is under ~1.2k tokens; without a cap the model occasionally
    # generates without stopping until the HTTP timeout (PROTOCOL.md, amendment A3).
    options = {"num_ctx": num_ctx, "seed": seed, "num_predict": 2048}
    start, stop, output_tokens, turns = time.time(), "attempts_exhausted", 0, 0
    with open(transcript_path, "w") as log:
        def record(event):
            log.write(json.dumps(event) + "\n")
            log.flush()

        record({"type": "start", "model": model, "options": options, "system": SYSTEM, "user": user})
        for turns in range(1, attempts + 1):
            try:
                r = chat(base_url, model, messages, options)
            except Exception as e:
                stop = f"api_error: {type(e).__name__}: {e}"
                turns -= 1
                break
            output_tokens += r.get("eval_count", 0)
            reply = r["message"].get("content", "")
            messages.append({"role": "assistant", "content": reply})
            blocks = CODE.findall(reply)
            if blocks:
                (ws / f"{module}.py").write_text(max(blocks, key=len))
                passed, output = run_tests(ws, env, test_file)
                feedback = None if passed else f"The tests failed:\n\n```\n{output}\n```\n\nReply with the complete corrected `{module}.py`."
            else:
                passed, output = False, ""
                feedback = f"Your reply did not contain a ```python code block. Reply with the complete `{module}.py`."
            record({"type": "attempt", "turn": turns, "reply": reply, "tests_passed": passed,
                    "test_output": output, "elapsed": time.time() - start})
            if passed:
                stop = "tests_passed"
                break
            messages.append({"role": "user", "content": feedback})
        result = {"type": "result", "stop": stop, "num_turns": turns, "output_tokens": output_tokens,
                  "final_message": messages[-1]["content"] if messages[-1]["role"] == "assistant" else "",
                  "is_error": stop.startswith("api_error") and turns == 0}
        record(result)
    return result
