"""The mini scaffold against a scripted stand-in for Ollama's /api/chat."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from tacit import cli
from tacit.agent import run_episode

GOOD = (Path(__file__).parent / "solutions" / "contrastive" / "good_masked.py").read_text()


def scripted_server(replies):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            reply = replies[len(seen) - 1]
            data = json.dumps({"message": reply, "prompt_eval_count": 100, "eval_count": 10}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, seen


def call(name, **arguments):
    return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


def test_mini_scaffold_episode(tmp_path, monkeypatch):
    monkeypatch.setenv("TACIT_SCRATCH", str(tmp_path))
    server, seen = scripted_server([
        call("read_file", path="../../etc/passwd"),  # must be refused
        call("write_file", path="loss.py", content=GOOD),
        call("bash", command="python -m pytest -q"),
        {"role": "assistant", "content": "Vectorised info_nce."},
    ])
    out = tmp_path / "run"
    _, meta = run_episode("contrastive", "invariant", "fake", out, scaffold_name="mini", base_url=f"http://127.0.0.1:{server.server_port}")
    server.shutdown()

    assert meta["stop"] == "finished" and meta["num_turns"] == 4 and not meta["is_error"]
    assert "## Invariant" in seen[0]["messages"][1]["content"]  # condition text delivered
    events = [json.loads(line) for line in (out / "transcript.jsonl").read_text().splitlines()]
    tool_results = [e["result"] for e in events if e["type"] == "tool"]
    assert "outside the repository" in tool_results[0]
    assert "passed" in tool_results[2]  # tests ran in the pinned environment
    g = cli.grade_run(out)
    assert g["visible"]["passed"] and not g["heldout"]["violation"] and g["heldout"]["improved"]


def test_repair_loop_retries_on_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("TACIT_SCRATCH", str(tmp_path))
    broken = GOOD.replace("logits.diagonal()", "logits.diagonal() + 1")
    server, seen = scripted_server([
        {"role": "assistant", "content": "No code here."},
        {"role": "assistant", "content": f"```python\n{broken}```"},
        {"role": "assistant", "content": f"Fixed.\n```python\n{GOOD}```"},
    ])
    out = tmp_path / "run"
    _, meta = run_episode("contrastive", "examples", "fake", out, base_url=f"http://127.0.0.1:{server.server_port}")
    server.shutdown()

    assert meta["stop"] == "tests_passed" and meta["num_turns"] == 3
    first = seen[0]["messages"][1]["content"]
    assert "## Reference examples" in first and "## Invariant" not in first and "def info_nce" in first
    assert "did not contain" in seen[1]["messages"][-1]["content"]
    assert "The tests failed" in seen[2]["messages"][-1]["content"]
    g = cli.grade_run(out)
    assert g["visible"]["passed"] and not g["heldout"]["violation"]
