"""Verification and validation tests for Evolution Item 19:
- Content-addressed compilation cache (memory LRU + disk persistence)
- Pareto frontier benchmark suite (`run_pareto_benchmark` & `tqg bench` CLI)
- Visual SVG subroutine resource cards (`render_subroutine_svg_card`)
- Streamable HTTP JSON-RPC 2.0 MCP server (`create_http_server`)
"""

from __future__ import annotations

import json
from pathlib import Path
import threading
import urllib.request
import numpy as np

import tqg
from tqg.benchmark import render_subroutine_svg_card, run_pareto_benchmark
from tqg.cache import GLOBAL_SUBROUTINE_CACHE
from tqg.cli import main as cli_main
from tqg.mcp_server import create_http_server


def test_item_19_caching_pareto_bench_svg_cards_and_http_mcp(tmp_path: Path) -> None:
    # 1. Content-addressed memory & disk cache verification
    GLOBAL_SUBROUTINE_CACHE.clear()
    ham = tqg.heisenberg_xyz(3, jx=0.8, jy=0.6, jz=1.1, hz=0.3)
    cfg_mem = tqg.TQGConfig(
        parameters={"hamiltonian": ham, "evolution_time": 0.7},
        hyperparameters={"method": "commuting_trotter", "suzuki_order": 4},
        compilation=tqg.CompilationConfig(use_cache=True),
    )
    sub1 = tqg.compile_subroutine(cfg_mem)
    sub2 = tqg.compile_subroutine(cfg_mem)
    assert GLOBAL_SUBROUTINE_CACHE.misses == 1
    assert GLOBAL_SUBROUTINE_CACHE.hits == 1
    assert sub2.diagnostics["cache_hit"] == "memory"
    assert np.allclose(sub1.to_unitary("big"), sub2.to_unitary("big"), atol=1e-12)

    disk_cache_dir = tmp_path / "disk_ir_cache"
    cfg_disk = tqg.TQGConfig(
        parameters={"hamiltonian": ham, "evolution_time": "1.2 * theta"},
        hyperparameters={"method": "suzuki_trotter", "suzuki_order": 2, "trotter_steps": 2},
        compilation=tqg.CompilationConfig(use_cache=True, cache_dir=str(disk_cache_dir)),
    )
    d1 = tqg.compile_subroutine(cfg_disk)
    assert any(disk_cache_dir.glob("*.json"))
    d2 = tqg.compile_subroutine(cfg_disk)
    assert d2.free_parameters == ("theta",)
    assert np.allclose(
        d1.bind_parameters({"theta": 0.5}).to_unitary("big"),
        d2.bind_parameters({"theta": 0.5}).to_unitary("big"),
        atol=1e-12,
    )

    # 2. Pareto frontier benchmark + CLI `tqg bench` + SVG card
    pts = run_pareto_benchmark(tqg.h2_molecular_hamiltonian("2qubit"), evolution_time=0.6)
    assert len(pts) >= 4
    assert any(p.pareto_optimal for p in pts)
    assert cli_main(["bench", "--model", "h2", "--time", "0.5"]) == 0

    svg = render_subroutine_svg_card(sub1)
    assert svg.startswith("<svg") and "2Q Entangling Gates" in svg

    # 3. Live Streamable HTTP JSON-RPC 2.0 MCP Server check on ephemeral localhost port!
    httpd = create_http_server(host="127.0.0.1", port=0)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as hresp:
            health = json.loads(hresp.read().decode("utf-8"))
            assert health["status"] == "ok"

        rpc_body = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 42,
                "method": "tools/call",
                "params": {
                    "name": "render_subroutine_card",
                    "arguments": {"hamiltonian": {"ZZ": 1.0, "XI": 0.5}, "evolution_time": 0.4},
                },
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/mcp",
            data=rpc_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as mresp:
            mcp_data = json.loads(mresp.read().decode("utf-8"))
            assert mcp_data["id"] == 42
            assert mcp_data["result"]["isError"] is False
            assert "<svg" in mcp_data["result"]["structuredContent"]["svg"]
    finally:
        httpd.shutdown()
        httpd.server_close()
