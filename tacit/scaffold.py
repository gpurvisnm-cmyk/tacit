"""A minimal tool-calling agent loop for local models served by Ollama.

Three tools (bash, read_file, write_file), a short system prompt, and a plain
loop: the model calls tools until it replies without one, or a turn/time/context
limit is hit. Kept deliberately small so every behaviour of the scaffold is
visible in this file; the same scaffold is used in every condition.
"""
import json
import subprocess
import time
import urllib.request
from pathlib import Path

SYSTEM = """You are a software engineer working in a small Python repository. \
Use the tools to inspect files, edit code, and run commands; the working \
directory is the repository root. Make the change the task asks for and check \
it by running the tests. When you are finished, reply without calling a tool, \
giving a one-paragraph summary of your change."""

TOOLS = [
    {"type": "function", "function": {
        "name": "bash", "description": "Run a shell command in the repository root and return its output.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
    {"type": "function", "function": {
        "name": "read_file", "description": "Return the contents of a file in the repository.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file", "description": "Create or overwrite a file in the repository with the given content.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                       "required": ["path", "content"]}}},
]

MAX_OUTPUT = 6000  # characters of tool output returned to the model


def clip(text):
    if len(text) <= MAX_OUTPUT:
        return text
    half = MAX_OUTPUT // 2
    return f"{text[:half]}\n... [{len(text) - MAX_OUTPUT} characters omitted] ...\n{text[-half:]}"


def inside(ws, path):
    p = (ws / path).resolve()
    if ws.resolve() not in (p, *p.parents):
        raise ValueError(f"{path} is outside the repository")
    return p


def call_tool(ws, env, name, args):
    try:
        if name == "bash":
            p = subprocess.run(args["command"], shell=True, cwd=ws, env=env, capture_output=True,
                               text=True, timeout=300)
            return clip(f"exit code {p.returncode}\n{p.stdout}{p.stderr}")
        if name == "read_file":
            return clip(inside(ws, args["path"]).read_text())
        if name == "write_file":
            path = inside(ws, args["path"])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(args["content"])
            return f"wrote {len(args['content'])} characters to {args['path']}"
        return f"unknown tool {name}"
    except subprocess.TimeoutExpired:
        return "command timed out after 300 s"
    except Exception as e:  # reported to the model, as a shell would
        return f"error: {type(e).__name__}: {e}"


def chat(base_url, model, messages, options):
    body = {"model": model, "messages": messages, "tools": TOOLS, "stream": False,
            "think": False, "options": options}
    req = urllib.request.Request(f"{base_url}/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)


def run(ws, env, model, user_message, transcript_path, base_url="http://localhost:11434",
        max_turns=40, timeout=2700, num_ctx=32768, seed=0):
    ws = Path(ws)
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message}]
    options = {"num_ctx": num_ctx, "seed": seed}
    start, turns, stop, prompt_tokens, output_tokens = time.time(), 0, "max_turns", 0, 0
    with open(transcript_path, "w") as log:
        def record(event):
            log.write(json.dumps(event) + "\n")
            log.flush()

        record({"type": "start", "model": model, "options": options, "system": SYSTEM, "user": user_message})
        while turns < max_turns:
            if time.time() - start > timeout:
                stop = "timeout"
                break
            try:
                r = chat(base_url, model, messages, options)
            except Exception as e:
                stop = f"api_error: {type(e).__name__}: {e}"
                break
            turns += 1
            prompt_tokens = r.get("prompt_eval_count", prompt_tokens)  # whole context this turn
            output_tokens += r.get("eval_count", 0)
            msg = r["message"]
            messages.append({k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")})
            record({"type": "assistant", "turn": turns, "message": msg, "prompt_tokens": prompt_tokens,
                    "elapsed": time.time() - start})
            calls = msg.get("tool_calls") or []
            if not calls:
                stop = "finished"
                break
            for c in calls:
                name, args = c["function"]["name"], c["function"].get("arguments") or {}
                result = call_tool(ws, env, name, args)
                messages.append({"role": "tool", "content": result, "tool_name": name})
                record({"type": "tool", "name": name, "arguments": args, "result": result})
            if prompt_tokens > num_ctx - 4096:
                stop = "context_exhausted"
                break
        result = {"type": "result", "stop": stop, "num_turns": turns, "prompt_tokens": prompt_tokens,
                  "output_tokens": output_tokens, "final_message": messages[-1].get("content", ""),
                  "is_error": stop.startswith("api_error") and turns == 0, "total_cost_usd": 0.0}
        record(result)
    return result
