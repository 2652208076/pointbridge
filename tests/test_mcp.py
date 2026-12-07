"""Protocol level: the stdio JSON-RPC loop must answer initialize/list/call."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _call(lines: list[dict]) -> list[dict]:
    payload = "".join(json.dumps(l) + "\n" for l in lines)
    proc = subprocess.run([sys.executable, "-m", "pointbridge", "mcp"],
                          input=payload, capture_output=True, text=True, timeout=120,
                          cwd=str(ROOT), env={**__import__("os").environ,
                                              "PYTHONPATH": str(ROOT / "src")})
    assert proc.returncode == 0, proc.stderr[-2000:]
    out = [json.loads(l) for l in proc.stdout.splitlines() if l.strip()]
    return out


def test_initialize_and_tools_list():
    msgs = _call([
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    ])
    init = next(m for m in msgs if m["id"] == 1)["result"]
    assert init["serverInfo"]["name"] == "pointbridge"
    assert "tools" in init["capabilities"]
    assert init["instructions"]

    tools = next(m for m in msgs if m["id"] == 2)["result"]["tools"]
    names = {t["name"] for t in tools}
    assert {"pb_run", "pb_ingest", "pb_reconstruct", "pb_calibrate", "pb_world_model",
            "pb_export", "pb_qa", "pb_status", "pb_query", "pb_list_jobs", "pb_demo",
            "pb_bench"} <= names
    assert len(tools) == len(names)
    for t in tools:
        assert t["inputSchema"]["type"] == "object"


def test_tool_call_error_is_reported_not_crashed():
    msgs = _call([
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
         "params": {"name": "pb_status", "arguments": {"job": "./definitely-not-a-job"}}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
         "params": {"name": "pb_nope", "arguments": {}}},
    ])
    bad_job = next(m for m in msgs if m["id"] == 2)["result"]
    assert bad_job["isError"] is True
    unknown = next(m for m in msgs if m["id"] == 3)
    assert unknown.get("error") or unknown["result"].get("isError")


def test_unknown_method_returns_jsonrpc_error():
    msgs = _call([{"jsonrpc": "2.0", "id": 1, "method": "resources/read", "params": {}}])
    assert msgs[0]["error"]["code"] == -32601
