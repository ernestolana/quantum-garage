"""TQG Tutorial: drive the MCP server over stdio exactly like an AI agent would.

Spawns `python -m tqg.mcp_server` (same as the `tqg-mcp` command), performs the MCP
handshake, lists tools, and calls `analyze_hamiltonian` and `simulate_hamiltonian`.

Run:  python examples/tutorial_mcp_client.py
"""

from __future__ import annotations

import json
import subprocess
import sys


def main() -> None:
    proc = subprocess.Popen(
        [sys.executable, "-m", "tqg.mcp_server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    next_id = 0

    def rpc(method: str, params: dict | None = None, notify: bool = False) -> dict | None:
        nonlocal next_id
        msg: dict = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        if not notify:
            next_id += 1
            msg["id"] = next_id
        proc.stdin.write(json.dumps(msg) + "\n")
        proc.stdin.flush()
        return None if notify else json.loads(proc.stdout.readline())

    init = rpc("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                              "clientInfo": {"name": "tutorial", "version": "1"}})
    print("server:", init["result"]["serverInfo"])
    rpc("notifications/initialized", notify=True)

    tools = rpc("tools/list")["result"]["tools"]
    print("tools available:", len(tools))

    def call(name: str, args: dict) -> dict:
        res = rpc("tools/call", {"name": name, "arguments": args})["result"]
        return json.loads(res["content"][0]["text"])

    ham = {"ZZII": -1.0, "IZZI": -1.0, "IIZZ": -1.0, "XIII": -0.7, "IXII": -0.7, "IIXI": -0.7, "IIIX": -0.7}
    info = call("analyze_hamiltonian", {"hamiltonian": ham, "evolution_time": 0.8})
    print("analysis keys:", sorted(info)[:8])

    out = call("simulate_hamiltonian", {
        "hamiltonian": ham, "evolution_time": 0.8, "method": "suzuki_trotter",
        "initial_state": "0000", "observables": [{"ZIII": 1.0}],
    })
    print("simulate keys:", sorted(out)[:10])
    print("fidelity:", out.get("fidelity_vs_exact"), "expectations:", out.get("expectation_values"))

    proc.stdin.close()
    proc.wait(timeout=10)


if __name__ == "__main__":
    main()
