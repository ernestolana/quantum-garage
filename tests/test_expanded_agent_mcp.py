"""Verification Suite for Pillar 5:
Expanded MCP Tools (`stdio` + Streamable `http`) & CLI Subcommands for Autonomous Scientific Agents.
"""

from __future__ import annotations

import io
import json
import threading
import urllib.request
import numpy as np

from tqg.cli import main as cli_main
from tqg.mcp_server import TQGToolServer, create_http_server, serve_stdio


def test_expanded_mcp_json_schemas_tools_resources_and_prompts() -> None:
    srv = TQGToolServer()
    tools = {t["name"]: t for t in srv.list_tools()}

    expected_new_tools = {
        "optimize_and_verify_circuit",
        "compile_qec_and_decode",
        "knit_or_teleport_multi_qpu",
        "run_quantum_krylov",
        "differentiate_and_optimize_subroutine",
        "compile_and_synthesize_pulses",
        "monitor_telemetry_and_recompile",
        "benchmark_native_kernel",
        "simulate_non_qubit_paradigm",
    }
    assert expected_new_tools.issubset(set(tools.keys()))
    for t_name in expected_new_tools:
        schema = tools[t_name]["inputSchema"]
        assert schema["type"] == "object"
        assert "properties" in schema

    # 1. optimize_and_verify_circuit (100-qubit equivalence + T-count reduction)
    opt_ver = srv.call_tool("optimize_and_verify_circuit", {"num_qubits": 100})
    assert opt_ver["num_qubits"] == 100
    assert opt_ver["optimized_t_count"] < opt_ver["original_t_count"]
    assert opt_ver["equivalent_up_to_global_phase"] is True
    assert opt_ver["verification_method"] == "heisenberg_pauli_generators"

    # 2. compile_qec_and_decode ([[72,12,6]] qLDPC BP-OSD + Surface-Code Lattice Surgery)
    qec_res = srv.call_tool(
        "compile_qec_and_decode",
        {"code_family": "bivariate_bicycle_qldpc", "phys_error_rate": 0.008, "shots": 60, "distance": 7},
    )
    assert qec_res["num_physical_qubits"] == 72 and qec_res["num_logical_qubits"] == 12
    assert qec_res["memory_experiment"]["logical_error_rate"] < 0.08
    assert qec_res["lattice_surgery"]["physical_qubit_footprint"] > 1000

    # 3. knit_or_teleport_multi_qpu (6^K gate knitting + ebit gate teleportation)
    mq_res = srv.call_tool("knit_or_teleport_multi_qpu", {"mode": "both", "num_qubits": 4})
    assert mq_res["knitting"]["num_cut_gates"] >= 1
    assert mq_res["teleportation"]["ebits_consumed"] >= 1
    assert "trajectory_clbits" in mq_res["teleportation"]

    # 4. run_quantum_krylov
    kry_res = srv.call_tool(
        "run_quantum_krylov",
        {"hamiltonian": {"model": "heisenberg", "num_qubits": 3}, "krylov_dim": 6, "dt": 0.4},
    )
    assert kry_res["absolute_error"] < 1e-3

    # 5. differentiate_and_optimize_subroutine (QNG optimization + Fubini-Study metric tensor)
    ag_res = srv.call_tool(
        "differentiate_and_optimize_subroutine",
        {
            "hamiltonian": {"model": "h2", "representation": "2qubit"},
            "diff_method": "adjoint",
            "compute_metric_tensor": True,
            "optimize": True,
            "optimizer": "qng",
            "max_iters": 25,
            "lr": 0.25,
        },
    )
    assert "fubini_study_metric_tensor" in ag_res
    assert ag_res["optimization"]["optimal_value"] < ag_res["optimization"]["initial_value"]

    # 6. compile_and_synthesize_pulses (OpenQASM 3 defcal + GRAPE sqrt_iswap)
    pulse_res = srv.call_tool(
        "compile_and_synthesize_pulses",
        {
            "action": "both",
            "modality": "superconducting_transmon",
            "grape_target_gate": "sqrt_iswap",
            "num_time_slices": 30,
        },
    )
    assert 'defcalgrammar "openpulse";' in pulse_res["pulse_schedule"]["openqasm3_defcal"]
    assert pulse_res["grape_synthesis"]["fidelity"] > 0.999

    # 7. monitor_telemetry_and_recompile (drift-triggered rerouting vs benign jitter)
    tel_drift = srv.call_tool(
        "monitor_telemetry_and_recompile",
        {
            "device_name": "ibm_eagle_patch",
            "num_device_qubits": 8,
            "degraded_qubits": {"0": {"t1_us": 8.0, "t2_us": 5.0}, "1": {"t1_us": 8.0, "t2_us": 5.0}},
            "degraded_couplers": {"0,1": {"two_qubit_error": 0.09}},
        },
    )
    assert tel_drift["live"]["recompiled"] is True or (0 not in tel_drift["live"]["physical_qubits"])

    # 8. benchmark_native_kernel
    bench_res = srv.call_tool(
        "benchmark_native_kernel",
        {"stabilizer_qubits": 1000, "equivalence_qubits": 100, "qldpc_shots": 50, "knitting_cuts": 3},
    )
    assert bench_res["core_info"]["has_native_rust_core"] is True
    assert bench_res["subsystems"]["stabilizer_1000q"]["speedup_x"] > 1.0

    # 9. simulate_non_qubit_paradigm across qudit, gaussian_cv, analog_rydberg, wire_abi
    for paradigm in ("qudit", "gaussian_cv", "analog_rydberg", "wire_abi"):
        p_res = srv.call_tool("simulate_non_qubit_paradigm", {"paradigm": paradigm})
        assert p_res["paradigm"] == paradigm

    # New MCP resources & prompts
    nc_res = json.loads(srv.read_resource("tqg://runtime/native_core")["text"])
    assert nc_res["has_native_rust_core"] is True
    hw_res = json.loads(srv.read_resource("tqg://hardware/telemetry_snapshots")["text"])
    assert "ibm_eagle_patch" in hw_res

    p1 = srv.get_prompt("optimize_variational_and_pulses_workflow", {"model_description": "TFIM"})
    p2 = srv.get_prompt("qec_and_drift_aware_compilation_workflow", {"device_name": "ibm_heron_tunable"})
    assert "differentiate_and_optimize_subroutine" in p1["messages"][0]["content"]["text"]
    assert "monitor_telemetry_and_recompile" in p2["messages"][0]["content"]["text"]


def test_mcp_stdio_and_streamable_http_transports_for_new_tools() -> None:
    # 1. Framed Content-Length stdio transport
    req_obj = {
        "jsonrpc": "2.0",
        "id": 42,
        "method": "tools/call",
        "params": {
            "name": "run_quantum_krylov",
            "arguments": {"hamiltonian": {"ZZ": -1.0, "XI": -0.5, "IX": -0.5}, "krylov_dim": 4},
        },
    }
    raw_body = json.dumps(req_obj).encode("utf-8")
    in_buf = io.BytesIO(f"Content-Length: {len(raw_body)}\r\n\r\n".encode("ascii") + raw_body)
    out_buf = io.BytesIO()
    assert serve_stdio(in_buf, out_buf) == 0
    out_text = out_buf.getvalue().decode("utf-8")
    assert "Content-Length:" in out_text
    json_part = out_text.split("\r\n\r\n", 1)[1]
    parsed = json.loads(json_part)
    assert parsed["result"]["isError"] is False
    assert parsed["result"]["structuredContent"]["absolute_error"] < 1e-6

    # 2. Streamable HTTP transport
    httpd = create_http_server(host="127.0.0.1", port=0)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as hresp:
            health = json.loads(hresp.read().decode("utf-8"))
            assert health["status"] == "ok" and health["tools"] >= 56

        http_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/mcp",
            data=json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 7,
                    "method": "tools/call",
                    "params": {
                        "name": "optimize_and_verify_circuit",
                        "arguments": {"num_qubits": 20},
                    },
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(http_req, timeout=10) as mresp:
            body = json.loads(mresp.read().decode("utf-8"))
            assert body["result"]["structuredContent"]["equivalent_up_to_global_phase"] is True
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_expanded_cli_subcommands_end_to_end(capsys: object) -> None:
    assert cli_main(["verify", "--qubits", "24"]) == 0
    assert cli_main(["qec", "--code", "steane_color", "--shots", "40"]) == 0
    assert cli_main(["multi-qpu", "--mode", "knit", "--qubits", "4"]) == 0
    assert cli_main(["krylov", "--model", "h2", "--krylov-dim", "4"]) == 0
    assert cli_main(["autograd", "--model", "h2", "--method", "adjoint", "--optimize", "--iters", "10"]) == 0
    assert cli_main(["pulse", "--action", "compile_schedule", "--modality", "neutral_atom"]) == 0
    assert cli_main(["telemetry", "--device", "ibm_eagle_patch", "--qubits", "6", "--jitter", "0.02"]) == 0
    assert cli_main(["accel-bench", "--stabilizer-qubits", "500", "--qldpc-shots", "30", "--knitting-cuts", "2"]) == 0
